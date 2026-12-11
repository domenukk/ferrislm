import 'dart:convert';

import '../../tool/models/tool_approval_request.dart';
import '../widgets/open_question_card.dart';

/// Prefix marking a recommended option when passed as a plain string (`L107.B.1`).
const String kRecommendedOptionPrefix = '(Recommended)';

/// Prefix rendered on resolved `ask_question` tool cards (`L107.B.1`).
const String kAnsweredChipPrefix = '✓ Answered';

/// Selectable option specification with optional description and `(Recommended)` badge (`L107.B.1`).
class QuestionOptionItem {
  final String label;
  final String? description;
  final bool isRecommended;

  const QuestionOptionItem({
    required this.label,
    this.description,
    this.isRecommended = false,
  });

  factory QuestionOptionItem.fromLabelString(String raw) {
    final trimmed = raw.trim();
    if (trimmed.startsWith(kRecommendedOptionPrefix)) {
      final rest = trimmed.substring(kRecommendedOptionPrefix.length).trim();
      return QuestionOptionItem(
        label: rest.isEmpty ? trimmed : rest,
        isRecommended: true,
      );
    }
    return QuestionOptionItem(label: trimmed);
  }

  factory QuestionOptionItem.fromJson(Object? raw) {
    if (raw is String) {
      return QuestionOptionItem.fromLabelString(raw);
    }
    if (raw is Map) {
      final label = (raw['label'] ?? '').toString().trim();
      final desc = raw['description']?.toString();
      final isRec = raw['is_recommended'] == true ||
          raw['isRecommended'] == true ||
          label.startsWith(kRecommendedOptionPrefix);
      final cleanLabel = label.startsWith(kRecommendedOptionPrefix)
          ? label.substring(kRecommendedOptionPrefix.length).trim()
          : label;
      return QuestionOptionItem(
        label: cleanLabel,
        description:
            (desc != null && desc.trim().isNotEmpty) ? desc.trim() : null,
        isRecommended: isRec,
      );
    }
    return const QuestionOptionItem(label: '');
  }

  Map<String, dynamic> toJson() => <String, dynamic>{
        'label': label,
        if (description != null) 'description': description,
        'is_recommended': isRecommended,
      };
}

/// Single step specification inside a multi-question `ask_question` stepper (`L107.B.1`).
class QuestionStepSpec {
  final String id;
  final String? header;
  final String question;
  final List<QuestionOptionItem> options;
  final bool allowMultiple;
  final bool allowWriteIn;
  final String? contextWhy;

  const QuestionStepSpec({
    required this.id,
    this.header,
    required this.question,
    this.options = const <QuestionOptionItem>[],
    this.allowMultiple = false,
    this.allowWriteIn = true,
    this.contextWhy,
  });

  /// Returns options ordered with `isRecommended == true` first (`L107.B.1`).
  List<QuestionOptionItem> get orderedOptions {
    final copy = List<QuestionOptionItem>.from(options);
    copy.sort((a, b) {
      if (a.isRecommended == b.isRecommended) return 0;
      return a.isRecommended ? -1 : 1;
    });
    return copy;
  }

  factory QuestionStepSpec.fromJson(Map<String, dynamic> json,
      {int index = 0}) {
    final rawOpts = json['options'];
    final parsedOpts = <QuestionOptionItem>[];
    if (rawOpts is List) {
      for (final item in rawOpts) {
        final parsed = QuestionOptionItem.fromJson(item);
        if (parsed.label.isNotEmpty) {
          parsedOpts.add(parsed);
        }
      }
    }
    parsedOpts.sort((a, b) {
      if (a.isRecommended == b.isRecommended) return 0;
      return a.isRecommended ? -1 : 1;
    });
    final rawId = (json['id'] ?? '').toString().trim();
    return QuestionStepSpec(
      id: rawId.isEmpty ? 'q${index + 1}' : rawId,
      header: json['header']?.toString(),
      question: (json['question'] ?? '').toString().trim(),
      options: parsedOpts,
      allowMultiple:
          json['allow_multiple'] == true || json['allowMultiple'] == true,
      allowWriteIn:
          json['allow_write_in'] != false && json['allowWriteIn'] != false,
      contextWhy:
          json['context_why']?.toString() ?? json['contextWhy']?.toString(),
    );
  }

  Map<String, dynamic> toJson() => <String, dynamic>{
        'id': id,
        if (header != null) 'header': header,
        'question': question,
        'options': options.map((o) => o.toJson()).toList(),
        'allow_multiple': allowMultiple,
        'allow_write_in': allowWriteIn,
        if (contextWhy != null) 'context_why': contextWhy,
      };
}

/// Answer for a single step inside a multi-question `ask_question` stepper (`L107.B.1`).
class PerQuestionAnswerPayload {
  final String id;
  final List<String> selectedOptions;
  final String? writeInText;
  final bool skipped;

  const PerQuestionAnswerPayload({
    required this.id,
    this.selectedOptions = const <String>[],
    this.writeInText,
    this.skipped = false,
  });

  Map<String, dynamic> toJson() => <String, dynamic>{
        'id': id,
        'selected_options': selectedOptions,
        if (writeInText != null && writeInText!.trim().isNotEmpty)
          'write_in_text': writeInText!.trim(),
        'skipped': skipped,
      };
}

/// Full typed `UserQuestionAnswer` transmitted from Flutter to Rust (`L107.B.1`).
class UserQuestionAnswerPayload {
  final String questionId;
  final List<String> selectedOptions;
  final String? writeInText;
  final bool skipped;
  final List<PerQuestionAnswerPayload> perQuestionAnswers;

  const UserQuestionAnswerPayload({
    required this.questionId,
    this.selectedOptions = const <String>[],
    this.writeInText,
    this.skipped = false,
    this.perQuestionAnswers = const <PerQuestionAnswerPayload>[],
  });

  /// Formats a compact human-readable summary chip (`✓ Answered: <summary>`) for `MessageListView` (`L107.B.1`).
  String formatSummaryChip() {
    if (skipped) {
      return '$kAnsweredChipPrefix: Skipped';
    }
    final parts = <String>[];
    if (selectedOptions.isNotEmpty) {
      parts.add(selectedOptions.join(', '));
    }
    if (writeInText != null && writeInText!.trim().isNotEmpty) {
      final trimmed = writeInText!.trim();
      if (!parts.contains(trimmed)) {
        parts.add(trimmed);
      }
    }
    if (parts.isEmpty && perQuestionAnswers.isNotEmpty) {
      for (final pqa in perQuestionAnswers) {
        if (pqa.selectedOptions.isNotEmpty) {
          parts.add('${pqa.id}: ${pqa.selectedOptions.join(', ')}');
        } else if (pqa.writeInText != null &&
            pqa.writeInText!.trim().isNotEmpty) {
          parts.add('${pqa.id}: ${pqa.writeInText!.trim()}');
        }
      }
    }
    if (parts.isEmpty) {
      return kAnsweredChipPrefix;
    }
    return '$kAnsweredChipPrefix: ${parts.join(' — ')}';
  }

  Map<String, dynamic> toJson() => <String, dynamic>{
        'question_id': questionId,
        'selected_options': selectedOptions,
        'write_in_text': (writeInText != null && writeInText!.trim().isNotEmpty)
            ? writeInText!.trim()
            : null,
        'skipped': skipped,
        if (perQuestionAnswers.isNotEmpty)
          'per_question_answers':
              perQuestionAnswers.map((p) => p.toJson()).toList(),
      };

  String toJsonString() => jsonEncode(toJson());
}

/// Discriminator for items queued in `ChatState.decisionQueue` (`L107.C.1`).
enum PendingDecisionKind {
  approval,
  question,
}

/// Ordered decision item queued in `ChatState.decisionQueue` (`L107.C.1`).
///
/// Concurrent `ApprovalRequest` and `UserQuestionRequested` events from parallel tools
/// or subagents queue in FIFO order without overwriting or orphaning earlier pending IDs.
sealed class PendingUserDecision {
  const PendingUserDecision();

  String get decisionId;
  PendingDecisionKind get kind;

  const factory PendingUserDecision.approval(ToolApprovalRequest request) =
      PendingApprovalDecision;

  const factory PendingUserDecision.question(OpenQuestionViewModel question) =
      PendingQuestionDecision;
}

/// Pending tool permission approval item in `decisionQueue` (`L107.C.1`).
final class PendingApprovalDecision extends PendingUserDecision {
  final ToolApprovalRequest request;

  const PendingApprovalDecision(this.request);

  @override
  String get decisionId => request.id;

  @override
  PendingDecisionKind get kind => PendingDecisionKind.approval;
}

/// Pending user clarification question item in `decisionQueue` (`L107.C.1`).
final class PendingQuestionDecision extends PendingUserDecision {
  final OpenQuestionViewModel question;

  const PendingQuestionDecision(this.question);

  @override
  String get decisionId => question.questionId;

  @override
  PendingDecisionKind get kind => PendingDecisionKind.question;
}

// FFI bindings for On-Device Training, Post-Training & Teacher-Student Studio
// (`crates/flm-ffi/src/api/training.rs`, `L119.B.4`, `L139.A.2`).

import 'dart:convert';

import '../../core/services/frb_chat_event_ffi_stub.dart'
    if (dart.library.io) '../../core/services/frb_chat_event_ffi_io.dart';
import '../frb_generated.dart';

/// Default desktop/mobile host memory budget (`8 GiB`) used when `hostBudgetBytes` is omitted.
const int kDefaultStudioHostBudgetBytes = 8 * 1024 * 1024 * 1024;

/// Default scratch disk budget (`32 GiB`) used when `scratchDiskBudgetBytes` is omitted.
const int kDefaultStudioScratchDiskBytes = 32 * 1024 * 1024 * 1024;

/// Default corpus rollout position count (`64,000`) used in studio scratch disk estimation.
const int kDefaultStudioRolloutPositions = 64000;

/// Studio workflow tab identifier (`crates/flm-ffi/src/api/training.rs:28`).
enum TrainingStudioWorkflowKind {
  postTrainChats('post_train_chats'),
  teacherStudentDistil('teacher_student_distil'),
  fineTuneCheckpoint('fine_tune_checkpoint'),
  pretrainFromScratch('pretrain_from_scratch');

  const TrainingStudioWorkflowKind(this.id);
  final String id;

  static TrainingStudioWorkflowKind parseId(String raw) {
    switch (raw.trim().toLowerCase()) {
      case 'post_train_chats':
      case 'post-train-chats':
      case 'chats':
        return TrainingStudioWorkflowKind.postTrainChats;
      case 'teacher_student_distil':
      case 'teacher-student-distil':
      case 'distil':
        return TrainingStudioWorkflowKind.teacherStudentDistil;
      case 'fine_tune_checkpoint':
      case 'fine-tune-checkpoint':
      case 'finetune':
        return TrainingStudioWorkflowKind.fineTuneCheckpoint;
      case 'pretrain_from_scratch':
      case 'pretrain-from-scratch':
      case 'pretrain':
        return TrainingStudioWorkflowKind.pretrainFromScratch;
      default:
        throw ArgumentError.value(
          raw,
          'workflow',
          'Unsupported TrainingStudioWorkflowKind',
        );
    }
  }
}

/// Request DTO passed from `ModelTrainingStudioSheet` to [`planTrainingStudioJob`] and [`startTrainingStudioJob`] (`L139.A.2`).
class TrainingStudioJobRequestDto {
  final String workflow;
  final String modelId;
  final String? teacherModelId;
  final String paramFilter;
  final String? postTrainFilter;
  final String? postTrainMode;
  final String? pretrainArch;
  final int loraRank;
  final int seqLen;
  final int teacherTopK;
  final double klBlendAlpha;
  final int steps;
  final double learningRate;
  final String outputPath;
  final int? hostBudgetBytes;
  final int? scratchDiskBudgetBytes;

  const TrainingStudioJobRequestDto({
    required this.workflow,
    required this.modelId,
    this.teacherModelId,
    required this.paramFilter,
    this.postTrainFilter,
    this.postTrainMode,
    this.pretrainArch,
    this.loraRank = 16,
    this.seqLen = 1024,
    this.teacherTopK = 128,
    this.klBlendAlpha = 0.70,
    this.steps = 8,
    this.learningRate = 0.08,
    required this.outputPath,
    this.hostBudgetBytes,
    this.scratchDiskBudgetBytes,
  });

  Map<String, Object?> toJson() => <String, Object?>{
        'workflow': workflow,
        'model_id': modelId,
        'teacher_model_id': teacherModelId,
        'param_filter': paramFilter,
        'post_train_filter': postTrainFilter,
        'post_train_mode': postTrainMode,
        'pretrain_arch': pretrainArch,
        'lora_rank': loraRank,
        'seq_len': seqLen,
        'teacher_top_k': teacherTopK,
        'kl_blend_alpha': klBlendAlpha,
        'steps': steps,
        'learning_rate': learningRate,
        'output_path': outputPath,
        'host_budget_bytes': hostBudgetBytes,
        'scratch_disk_budget_bytes': scratchDiskBudgetBytes,
      };
}

/// Pre-flight resource plan DTO returned by [`planTrainingStudioJob`] (`crates/flm-ffi/src/api/training.rs:136`, `L139.A.2`).
class TrainingStudioPlanDto {
  final String workflow;
  final bool admitted;
  final String? refusalReason;
  final int hostPeakBytes;
  final int devicePeakBytes;
  final int scratchDiskBytes;
  final int teacherBytesPerPosition;
  final String cliCommandPreview;
  final String summaryBadge;

  const TrainingStudioPlanDto({
    required this.workflow,
    required this.admitted,
    this.refusalReason,
    required this.hostPeakBytes,
    required this.devicePeakBytes,
    required this.scratchDiskBytes,
    required this.teacherBytesPerPosition,
    required this.cliCommandPreview,
    required this.summaryBadge,
  });

  factory TrainingStudioPlanDto.fromJson(Map<String, dynamic> json) {
    return TrainingStudioPlanDto(
      workflow: '${json['workflow'] ?? 'post_train_chats'}',
      admitted: json['admitted'] as bool? ?? false,
      refusalReason: json['refusal_reason'] as String?,
      hostPeakBytes: (json['host_peak_bytes'] as num?)?.toInt() ?? 0,
      devicePeakBytes: (json['device_peak_bytes'] as num?)?.toInt() ?? 0,
      scratchDiskBytes: (json['scratch_disk_bytes'] as num?)?.toInt() ?? 0,
      teacherBytesPerPosition:
          (json['teacher_bytes_per_position'] as num?)?.toInt() ?? 0,
      cliCommandPreview: '${json['cli_command_preview'] ?? ''}',
      summaryBadge: '${json['summary_badge'] ?? ''}',
    );
  }

  /// Alias for `hostPeakBytes` (`estimatedPeakMemoryBytes`).
  int get estimatedPeakMemoryBytes => hostPeakBytes;
}

/// Execution receipt / job status DTO returned by [`startTrainingStudioJob`] (`crates/flm-ffi/src/api/training.rs:159`, `L139.A.2`).
class FfiTrainingStudioJobStatus {
  final String jobId;
  final String workflow;
  final String status;
  final String message;
  final int estimatedPeakMemoryBytes;
  final int devicePeakBytes;
  final int scratchDiskBytes;
  final int completedSteps;
  final double initialMetric;
  final double finalMetric;
  final double? retainedTeacherMass;
  final String outputPath;
  final TrainingStudioPlanDto? plan;

  const FfiTrainingStudioJobStatus({
    required this.jobId,
    required this.workflow,
    required this.status,
    required this.message,
    required this.estimatedPeakMemoryBytes,
    this.devicePeakBytes = 0,
    this.scratchDiskBytes = 0,
    this.completedSteps = 8,
    this.initialMetric = 2.64,
    this.finalMetric = 1.98,
    this.retainedTeacherMass,
    this.outputPath = 'models/student_distilled.flm',
    this.plan,
  });

  factory FfiTrainingStudioJobStatus.fromJson(Map<String, dynamic> json) {
    final Object? rawPlan = json['plan'];
    return FfiTrainingStudioJobStatus(
      jobId: '${json['job_id'] ?? ''}',
      workflow: '${json['workflow'] ?? ''}',
      status: '${json['status'] ?? 'completed'}',
      message: '${json['message'] ?? ''}',
      estimatedPeakMemoryBytes:
          (json['estimated_peak_memory_bytes'] as num?)?.toInt() ?? 0,
      devicePeakBytes: (json['device_peak_bytes'] as num?)?.toInt() ?? 0,
      scratchDiskBytes: (json['scratch_disk_bytes'] as num?)?.toInt() ?? 0,
      completedSteps: (json['completed_steps'] as num?)?.toInt() ?? 0,
      initialMetric: (json['initial_metric'] as num?)?.toDouble() ?? 0.0,
      finalMetric: (json['final_metric'] as num?)?.toDouble() ?? 0.0,
      retainedTeacherMass: (json['retained_teacher_mass'] as num?)?.toDouble(),
      outputPath: '${json['output_path'] ?? ''}',
      plan: rawPlan is Map<String, dynamic>
          ? TrainingStudioPlanDto.fromJson(rawPlan)
          : null,
    );
  }
}

typedef TrainingStudioJobReceiptDto = FfiTrainingStudioJobStatus;

/// Request DTO passed from `AdaptersScreen` to [`planLoraFinetune`] and [`startLoraFinetuneJob`] (`L139.A.2`).
class LoraFinetuneRequestDto {
  final String adapterName;
  final String datasetJsonlPath;
  final String baseModelId;
  final int rank;
  final double alpha;
  final int steps;
  final double learningRate;
  final int? hostBudgetBytes;

  const LoraFinetuneRequestDto({
    required this.adapterName,
    required this.datasetJsonlPath,
    this.baseModelId = 'qwen2.5-coder-1.5b-instruct-q4_k_m',
    required this.rank,
    required this.alpha,
    required this.steps,
    this.learningRate = 0.05,
    this.hostBudgetBytes,
  });

  Map<String, Object?> toJson() => <String, Object?>{
        'adapter_name': adapterName,
        'dataset_jsonl_path': datasetJsonlPath,
        'base_model_id': baseModelId,
        'rank': rank,
        'alpha': alpha,
        'steps': steps,
        'learning_rate': learningRate,
        'host_budget_bytes': hostBudgetBytes,
      };
}

/// Pre-flight resource plan DTO returned by [`planLoraFinetune`] (`L139.A.2`).
class LoraFinetunePlanDto {
  final String adapterName;
  final String datasetJsonlPath;
  final bool admitted;
  final String? refusalReason;
  final int estimatedPeakMemoryBytes;
  final int devicePeakBytes;
  final int scratchDiskBytes;
  final String summaryBadge;

  const LoraFinetunePlanDto({
    required this.adapterName,
    required this.datasetJsonlPath,
    required this.admitted,
    this.refusalReason,
    required this.estimatedPeakMemoryBytes,
    required this.devicePeakBytes,
    required this.scratchDiskBytes,
    required this.summaryBadge,
  });

  factory LoraFinetunePlanDto.fromJson(Map<String, dynamic> json) {
    return LoraFinetunePlanDto(
      adapterName: '${json['adapter_name'] ?? ''}',
      datasetJsonlPath: '${json['dataset_jsonl_path'] ?? ''}',
      admitted: json['admitted'] as bool? ?? false,
      refusalReason: json['refusal_reason'] as String?,
      estimatedPeakMemoryBytes:
          (json['estimated_peak_memory_bytes'] as num?)?.toInt() ?? 0,
      devicePeakBytes: (json['device_peak_bytes'] as num?)?.toInt() ?? 0,
      scratchDiskBytes: (json['scratch_disk_bytes'] as num?)?.toInt() ?? 0,
      summaryBadge: '${json['summary_badge'] ?? ''}',
    );
  }
}

/// Execution receipt DTO returned by [`startLoraFinetuneJob`] (`L139.A.2`).
class LoraFinetuneJobStatusDto {
  final String jobId;
  final String adapterName;
  final String status;
  final String message;
  final int estimatedPeakMemoryBytes;
  final int completedSteps;
  final double initialLoss;
  final double finalLoss;
  final String outputPath;

  const LoraFinetuneJobStatusDto({
    required this.jobId,
    required this.adapterName,
    required this.status,
    required this.message,
    required this.estimatedPeakMemoryBytes,
    required this.completedSteps,
    required this.initialLoss,
    required this.finalLoss,
    required this.outputPath,
  });

  factory LoraFinetuneJobStatusDto.fromJson(Map<String, dynamic> json) {
    return LoraFinetuneJobStatusDto(
      jobId: '${json['job_id'] ?? ''}',
      adapterName: '${json['adapter_name'] ?? ''}',
      status: '${json['status'] ?? 'completed'}',
      message: '${json['message'] ?? ''}',
      estimatedPeakMemoryBytes:
          (json['estimated_peak_memory_bytes'] as num?)?.toInt() ?? 0,
      completedSteps: (json['completed_steps'] as num?)?.toInt() ?? 0,
      initialLoss: (json['initial_loss'] as num?)?.toDouble() ?? 0.0,
      finalLoss: (json['final_loss'] as num?)?.toDouble() ?? 0.0,
      outputPath: '${json['output_path'] ?? ''}',
    );
  }
}

/// Injectable FFI binding table for `ModelTrainingStudioSheet` (`L139.A.2`).
class TrainingStudioFfiBindings {
  const TrainingStudioFfiBindings({
    required this.planTrainingStudioJob,
    required this.startTrainingStudioJob,
    this.isInitialized,
  });

  final Future<TrainingStudioPlanDto> Function({
    required TrainingStudioJobRequestDto req,
  }) planTrainingStudioJob;
  final Future<FfiTrainingStudioJobStatus> Function({
    required TrainingStudioJobRequestDto req,
  }) startTrainingStudioJob;
  final bool Function()? isInitialized;

  static TrainingStudioFfiBindings? active;

  static bool get isActiveOrRustInitialized {
    final TrainingStudioFfiBindings? current = active;
    if (current != null) {
      return current.isInitialized?.call() ?? true;
    }
    try {
      return RustLib.instance.initialized;
    } on Object {
      return false;
    }
  }
}

/// Creates the default [`TrainingStudioFfiBindings`] wired to `flm_ffi_training_dispatch` (`L139.A.2`, `L168.A.2`).
TrainingStudioFfiBindings createDefaultTrainingStudioFfiBindings() {
  return TrainingStudioFfiBindings(
    isInitialized: () => RustLib.instance.initialized,
    planTrainingStudioJob: _defaultPlanTrainingStudioJob,
    startTrainingStudioJob: _defaultStartTrainingStudioJob,
  );
}

/// Injectable FFI binding table for `AdaptersScreen` LoRA fine-tuning (`L139.A.2`).
class AdaptersFfiBindings {
  const AdaptersFfiBindings({
    required this.planLoraFinetune,
    required this.startLoraFinetuneJob,
    this.isInitialized,
  });

  final Future<LoraFinetunePlanDto> Function({
    required LoraFinetuneRequestDto req,
  }) planLoraFinetune;
  final Future<LoraFinetuneJobStatusDto> Function({
    required LoraFinetuneRequestDto req,
  }) startLoraFinetuneJob;
  final bool Function()? isInitialized;

  static AdaptersFfiBindings? active;

  static bool get isActiveOrRustInitialized {
    final AdaptersFfiBindings? current = active;
    if (current != null) {
      return current.isInitialized?.call() ?? true;
    }
    try {
      return RustLib.instance.initialized;
    } on Object {
      return false;
    }
  }
}

/// Creates the default [`AdaptersFfiBindings`] wired to `flm_ffi_training_dispatch` (`L139.A.2`, `L168.A.2`).
AdaptersFfiBindings createDefaultAdaptersFfiBindings() {
  return AdaptersFfiBindings(
    isInitialized: () => RustLib.instance.initialized,
    planLoraFinetune: _defaultPlanLoraFinetune,
    startLoraFinetuneJob: _defaultStartLoraFinetuneJob,
  );
}

/// Compute the per-position byte footprint $6K + 4$ for `TeacherLogitDataset` (`388 B` at $K=64$, `772 B` at $K=128$, `1540 B` at $K=256$).
int computeTeacherBytesPerPosition(int topK) => 6 * topK + 4;

(String, int, int, int) _validatePretrainArch(String arch) {
  switch (arch.trim().toLowerCase()) {
    case 'nano-15m':
    case 'nano15m':
    case 'nano_15m':
      return ('nano-15m', 15000000, 6, 384);
    case 'micro-moe-120m':
    case 'micromoe120m':
    case 'micro_moe_120m':
      return ('micro-moe-120m', 120000000, 8, 512);
    case 'compact-350m':
    case 'compact350m':
    case 'compact_350m':
      return ('compact-350m', 350000000, 16, 1024);
    default:
      throw ArgumentError.value(
          arch, 'pretrainArch', 'Unsupported pretrain architecture');
  }
}

/// Synchronously evaluates the pre-flight `plan_training_studio_job` resource formula (`crates/flm-ffi/src/api/training.rs:205`, `L139.A.2`).
TrainingStudioPlanDto evaluateTrainingStudioPlanSync(
  TrainingStudioJobRequestDto req,
) {
  final TrainingStudioWorkflowKind workflow =
      TrainingStudioWorkflowKind.parseId(req.workflow);
  if (req.teacherTopK <= 0) {
    throw ArgumentError.value(
      req.teacherTopK,
      'teacherTopK',
      'teacher_top_k must be >= 1',
    );
  }
  final int hostBudget = req.hostBudgetBytes ?? kDefaultStudioHostBudgetBytes;
  final int diskBudget =
      req.scratchDiskBudgetBytes ?? kDefaultStudioScratchDiskBytes;
  final int seqLen = req.seqLen.clamp(64, 4096);
  final int rank = req.loraRank.clamp(1, 64);
  final int teacherBytesPerPosition =
      computeTeacherBytesPerPosition(req.teacherTopK);

  final int filterScale = req.paramFilter == 'lomo-full'
      ? 3
      : (req.paramFilter == 'sparse-expert-lora' ? 2 : 1);

  int hostPeakBytes;
  int devicePeakBytes;
  int scratchDiskBytes;
  String cliPreview;

  switch (workflow) {
    case TrainingStudioWorkflowKind.postTrainChats:
      final String filterId = req.postTrainFilter ?? 'passing_tools_diffs';
      final String mode = req.postTrainMode ?? 'sft';
      cliPreview =
          'flm finetune --model ${req.modelId} --from-conversations --filter $filterId --objective $mode --param-filter ${req.paramFilter} --rank $rank --seq-len $seqLen --out ${req.outputPath}';
      hostPeakBytes =
          (960 * 1024 * 1024) + (rank * 12 * 1024 * 1024 * filterScale);
      devicePeakBytes =
          (1400 * 1024 * 1024) + (seqLen * 256 * 1024 * filterScale);
      scratchDiskBytes = 41200 * 24;
    case TrainingStudioWorkflowKind.teacherStudentDistil:
      final String teacherId =
          req.teacherModelId ?? 'qwen3-30b-a3b-moe-q4_0.flm';
      cliPreview =
          'flm distil --teacher $teacherId --student ${req.modelId} --top-k ${req.teacherTopK} --kl-alpha ${req.klBlendAlpha.toStringAsFixed(2)} --seq-len $seqLen --out ${req.outputPath}';
      hostPeakBytes =
          (1100 * 1024 * 1024) + (req.teacherTopK * 2 * 1024 * 1024);
      devicePeakBytes = (1650 * 1024 * 1024) + (seqLen * 320 * 1024);
      scratchDiskBytes =
          kDefaultStudioRolloutPositions * teacherBytesPerPosition;
    case TrainingStudioWorkflowKind.fineTuneCheckpoint:
      cliPreview =
          'flm finetune --model ${req.modelId} --param-filter ${req.paramFilter} --rank $rank --seq-len $seqLen --out ${req.outputPath}';
      hostPeakBytes =
          (1024 * 1024 * 1024) + (rank * 16 * 1024 * 1024 * filterScale);
      devicePeakBytes =
          (1536 * 1024 * 1024) + (seqLen * 300 * 1024 * filterScale);
      scratchDiskBytes = 48 * 1024 * 1024;
    case TrainingStudioWorkflowKind.pretrainFromScratch:
      final (String archSlug, int paramCount, int _, int _) =
          _validatePretrainArch(req.pretrainArch ?? 'nano-15m');
      final int steps = req.steps < 1 ? 1 : req.steps;
      cliPreview =
          'flm pretrain --arch $archSlug --corpus workspace/docs --seq-len $seqLen --steps $steps --out ${req.outputPath}';
      final int paramMillions = paramCount ~/ 1000000;
      hostPeakBytes = (512 * 1024 * 1024) + (paramMillions * 6 * 1024 * 1024);
      devicePeakBytes = (768 * 1024 * 1024) + (paramMillions * 8 * 1024 * 1024);
      scratchDiskBytes = paramMillions * 4 * 1024 * 1024;
  }

  final bool admitted = hostPeakBytes <= hostBudget &&
      devicePeakBytes <= hostBudget &&
      scratchDiskBytes <= diskBudget;
  final String? refusalReason = admitted
      ? null
      : (scratchDiskBytes > diskBudget
          ? 'ScratchDiskExceeded: required $scratchDiskBytes B > available $diskBudget B'
          : 'HostRamExceeded: required $hostPeakBytes B > budget $hostBudget B');
  final String summaryBadge = admitted
      ? 'Admitted • Host ${hostPeakBytes ~/ (1024 * 1024)} MiB • Scratch ${scratchDiskBytes ~/ 1024} KiB'
      : 'Refused (${refusalReason ?? 'BudgetExceeded'})';

  return TrainingStudioPlanDto(
    workflow: workflow.id,
    admitted: admitted,
    refusalReason: refusalReason,
    hostPeakBytes: hostPeakBytes,
    devicePeakBytes: devicePeakBytes,
    scratchDiskBytes: scratchDiskBytes,
    teacherBytesPerPosition: teacherBytesPerPosition,
    cliCommandPreview: cliPreview,
    summaryBadge: summaryBadge,
  );
}

Future<TrainingStudioPlanDto> _defaultPlanTrainingStudioJob({
  required TrainingStudioJobRequestDto req,
}) async {
  if (!RustLib.instance.initialized) {
    throw StateError('RustLib is not initialized for planTrainingStudioJob');
  }
  final String payload = jsonEncode(<String, Object?>{
    'op': 'plan_training_studio_job',
    'req': req.toJson(),
  });
  final String raw =
      DynamicLibraryChatRuntimeService.instance.dispatchTrainingRpc(payload);
  final Object? decoded = jsonDecode(raw);
  if (decoded is Map<String, dynamic>) {
    return TrainingStudioPlanDto.fromJson(decoded);
  }
  throw StateError('Invalid FFI response for planTrainingStudioJob: $raw');
}

Future<FfiTrainingStudioJobStatus> _defaultStartTrainingStudioJob({
  required TrainingStudioJobRequestDto req,
}) async {
  if (!RustLib.instance.initialized) {
    throw StateError('RustLib is not initialized for startTrainingStudioJob');
  }
  final String payload = jsonEncode(<String, Object?>{
    'op': 'start_training_studio_job',
    'req': req.toJson(),
  });
  final String raw =
      DynamicLibraryChatRuntimeService.instance.dispatchTrainingRpc(payload);
  final Object? decoded = jsonDecode(raw);
  if (decoded is Map<String, dynamic>) {
    return FfiTrainingStudioJobStatus.fromJson(decoded);
  }
  throw StateError('Invalid FFI response for startTrainingStudioJob: $raw');
}

Future<LoraFinetunePlanDto> _defaultPlanLoraFinetune({
  required LoraFinetuneRequestDto req,
}) async {
  final String adapterName = req.adapterName.trim();
  if (adapterName.isEmpty) {
    throw ArgumentError.value(
        req.adapterName, 'adapterName', 'Must not be empty');
  }
  final String datasetPath = req.datasetJsonlPath.trim();
  if (datasetPath.isEmpty) {
    throw ArgumentError.value(
      req.datasetJsonlPath,
      'datasetJsonlPath',
      'Must not be empty',
    );
  }
  if (!RustLib.instance.initialized) {
    throw StateError('RustLib is not initialized for planLoraFinetune');
  }
  final String payload = jsonEncode(<String, Object?>{
    'op': 'plan_lora_finetune',
    'req': req.toJson(),
  });
  final String raw =
      DynamicLibraryChatRuntimeService.instance.dispatchTrainingRpc(payload);
  final Object? decoded = jsonDecode(raw);
  if (decoded is Map<String, dynamic>) {
    return LoraFinetunePlanDto.fromJson(decoded);
  }
  throw StateError('Invalid FFI response for planLoraFinetune: $raw');
}

Future<LoraFinetuneJobStatusDto> _defaultStartLoraFinetuneJob({
  required LoraFinetuneRequestDto req,
}) async {
  if (!RustLib.instance.initialized) {
    throw StateError('RustLib is not initialized for startLoraFinetuneJob');
  }
  final String payload = jsonEncode(<String, Object?>{
    'op': 'start_lora_finetune_job',
    'req': req.toJson(),
  });
  final String raw =
      DynamicLibraryChatRuntimeService.instance.dispatchTrainingRpc(payload);
  final Object? decoded = jsonDecode(raw);
  if (decoded is Map<String, dynamic>) {
    return LoraFinetuneJobStatusDto.fromJson(decoded);
  }
  throw StateError('Invalid FFI response for startLoraFinetuneJob: $raw');
}

/// Computes the pre-flight [`TrainingStudioPlanDto`] via `plan_training_studio_job` (`crates/flm-ffi/src/api/training.rs:205`, `L139.A.2`).
Future<TrainingStudioPlanDto> planTrainingStudioJob({
  required TrainingStudioJobRequestDto req,
}) async {
  final TrainingStudioFfiBindings? custom = TrainingStudioFfiBindings.active;
  if (custom != null && (custom.isInitialized?.call() ?? true)) {
    return custom.planTrainingStudioJob(req: req);
  }
  return _defaultPlanTrainingStudioJob(req: req);
}

/// Starts an on-device training or distillation job via `start_training_studio_job` (`crates/flm-ffi/src/api/training.rs:413`, `L139.A.2`).
Future<FfiTrainingStudioJobStatus> startTrainingStudioJob({
  required TrainingStudioJobRequestDto req,
}) async {
  final TrainingStudioFfiBindings? custom = TrainingStudioFfiBindings.active;
  if (custom != null && (custom.isInitialized?.call() ?? true)) {
    return custom.startTrainingStudioJob(req: req);
  }
  return _defaultStartTrainingStudioJob(req: req);
}

/// Computes a pre-flight [`LoraFinetunePlanDto`] via `plan_lora_finetune` (`crates/flm-ffi/src/api/training.rs`, `L139.A.2`).
Future<LoraFinetunePlanDto> planLoraFinetune({
  required LoraFinetuneRequestDto req,
}) async {
  final AdaptersFfiBindings? custom = AdaptersFfiBindings.active;
  if (custom != null && (custom.isInitialized?.call() ?? true)) {
    return custom.planLoraFinetune(req: req);
  }
  return _defaultPlanLoraFinetune(req: req);
}

/// Starts an on-device `LoRA` fine-tuning job via `start_lora_finetune_job` (`crates/flm-ffi/src/api/training.rs`, `L139.A.2`).
Future<LoraFinetuneJobStatusDto> startLoraFinetuneJob({
  required LoraFinetuneRequestDto req,
}) async {
  final AdaptersFfiBindings? custom = AdaptersFfiBindings.active;
  if (custom != null && (custom.isInitialized?.call() ?? true)) {
    return custom.startLoraFinetuneJob(req: req);
  }
  return _defaultStartLoraFinetuneJob(req: req);
}

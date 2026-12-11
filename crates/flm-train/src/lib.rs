#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

pub mod adapter;
pub mod backward;
pub mod dataset;
pub mod distil;
pub mod dspark_distil;
pub mod eval;
pub mod finetune;
pub mod forward;
pub mod ops;
pub mod optim;
pub mod param_filter;
pub mod prerouter_trainer;
pub mod pretrain;
pub mod saved;
pub mod student;
pub mod studio;
pub mod tape;
pub mod trainer;

pub use adapter::{
    AdapterConfig, AdapterConversionReceipt, AdapterLayoutKind, AdapterMergeReceipt,
    AdapterMergeRequest, AdapterScaleSource, DEFAULT_MERGE_MAX_KL, ERR_ADAPTER_IO,
    ERR_MERGE_QUALITY_GATE_FAILED, LoadedAdapterBundle, PEFT_ADAPTER_CONFIG_FILENAME,
    PEFT_ADAPTER_WEIGHTS_FILENAME, TinyAdapterModel, convert_legacy_adapter_to_peft,
    merge_adapter_into_quantized_checkpoint,
};
pub use backward::{
    AdamWStepHyperParams, ChunkedCrossEntropySpec, DEFAULT_GRAD_CHECK_EPS, FrozenMoeExpert4Bit,
    FusedKdaGateBackwardGrads, FusedKdaGateBackwardInputs, GRAD_CHECK_MAX_ABS_TOLERANCE,
    GqaBackwardGrads, GqaBackwardSpec, GqaQGateBackwardGrads, GqaQGateBackwardInputs, GqaQueryMode,
    KdaChunkBackwardGrads, KdaChunkBackwardInputs, KdaChunkBackwardSpec, KdaDecayMode,
    KdaLayerParams, LoraAttentionVariant, LoraBackwardGrads, LoraBackwardSpec, LoraFfnVariant,
    LoraLayerArch, LoraRotaryMode, MlaBackwardGrads, MlaBackwardMemoryReport, MlaBackwardSpec,
    MoeLayerParams, NormGateActivation, RmsNormGatedBackwardGrads, RmsNormGatedBackwardInputs,
    RopeBackwardSpec, RouterTopkBackwardSpec, RouterTopkMode, ShortConv1dBackwardGrads,
    ShortConv1dBackwardSpec, TRANSPOSED_QMV_TILE_SIZE, TransposedQmm4BitSpec, adamw_step_cpu,
    adamw_step_gpu, attention_gqa_backward_cpu, attention_gqa_backward_gpu,
    attention_gqa_forward_causal_cpu, attention_mla_backward_cpu, attention_mla_backward_gpu,
    attention_mla_latent_forward_cpu, central_finite_difference_grad,
    chunked_cross_entropy_backward_cpu, chunked_cross_entropy_backward_gpu,
    fused_kda_gate_backward_cpu, fused_kda_gate_backward_gpu, fused_kda_gate_forward_cpu,
    gelu_backward_cpu, gelu_backward_gpu, gelu_tanh_forward_cpu, global_norm_cpu, global_norm_gpu,
    gqa_q_gate_backward_cpu, gqa_q_gate_backward_gpu, gqa_q_gate_forward_cpu,
    kda_chunk_backward_cpu, kda_chunk_backward_gpu, l2norm_backward_cpu, l2norm_backward_gpu,
    l2norm_forward_cpu, lora_backward_cpu, lora_backward_gpu, lora_forward_cpu, max_abs_diff,
    mrope_backward_cpu, mrope_backward_gpu, qmm_transposed_4bit_cpu, qmm_transposed_4bit_gpu,
    qmv_transposed_4bit_cpu, qmv_transposed_4bit_gpu, rmsnorm_backward_cpu, rmsnorm_backward_gpu,
    rmsnorm_gated_backward_cpu, rmsnorm_gated_backward_gpu, rope_backward_cpu, rope_backward_gpu,
    router_topk_backward_cpu, router_topk_backward_gpu, router_topk_forward_cpu,
    short_conv1d_backward_cpu, short_conv1d_backward_gpu, short_conv1d_with_bias_forward_cpu,
    silu_backward_cpu, silu_backward_gpu, swiglu_backward_cpu, swiglu_backward_gpu,
};
pub use dataset::{
    ERR_INVALID_SFT_JSONL, ERR_INVALID_TOKEN_BIN, JsonlChatTurn, JsonlSftConfig, JsonlSftDataset,
    JsonlSftExample, PackedSftBatch, SFT_IGNORE_INDEX, TOKEN_BIN_HEADER_BYTES, TOKEN_BIN_MAGIC,
    TOKEN_BIN_VERSION, TokenBinDataset, TokenBinHeader, TokenBinRecord, TokenBinWriter,
    TokenizedSftSequence, tokenize_sft_example_with_template,
};
pub use distil::{
    COVERAGE_LOW_QUANTILE_P10, DEFAULT_TEACHER_COVERAGE_FLOOR, DEFAULT_TEACHER_TOP_K,
    TeacherCoverageAudit, TeacherLogitDataset, TeacherPositionRecord, TrainableLinear,
    compute_retained_mass_stats, embedding_backward, kl_to_teacher_and_ce_loss_grad,
    plan_distil_job_with_scratch_term, run_teacher_logit_dump,
    run_teacher_logit_dump_with_coverage_floor, teacher_scratch_disk_bytes,
};
pub use dspark_distil::*;
pub use eval::{
    ERR_EVAL_CORPUS_TOO_SHORT, ERR_EVAL_VOCAB_MISMATCH, EvalMetricSet, StreamingEvalReport,
    StreamingLogitModel, evaluate_streaming_ppl_and_kl,
};
pub use finetune::{
    AdapterCatalogEntry, BatteryStatus, CONVERSATION_ADAPTERS_FILENAME, ConversationAdapterStore,
    DEFAULT_RESOURCE_SLACK_BYTES, DEFAULT_RESOURCE_SLACK_FRACTION, DURABLE_LEDGER_FILENAME,
    DevicePauseReason, DeviceStatusPolicy, DeviceStatusSnapshot, DurableJobLedger,
    ExecutionControlHandle, ExecutionState, FinetuneJobReceipt, FinetuneJobRequest,
    FinetuneJobStatus, FinetuneStepCheckpoint, JobError, JobResourceCapViolation, JobResourceKind,
    JobResourceLimits, MIN_RECORDED_LOSS_DECREASE_MARGIN, MIN_UNPLUGGED_BATTERY_PERCENT,
    PEFT_GOLDEN_LOSS_TOLERANCE, PEFT_GOLDEN_PROVENANCE, PEFT_TINY_GOLDEN_LOSS_CURVE,
    PeftExportDescriptor, RamBudgetClass, STEP_CHECKPOINT_FILENAME, StepBoundaryDecision,
    list_adapters_in_dir, plan_and_admit_job_for_class, plan_finetune_job, run_finetune_job,
    run_finetune_job_controlled, run_finetune_job_controlled_with_device,
    run_finetune_job_with_schedule_and_device,
};
pub use flm_model::modules::lora::{LoraTargetKind, PagedExpertLoraBank, SparseMoeLoraGrads};
pub use forward::{
    ChunkedCrossEntropyConfig, ChunkedCrossEntropyReport, ERR_INVALID_CHUNKED_CE_ARGS,
    ERR_INVALID_MASK_PLAN, LmHeadProjection, SequenceMaskPlan,
    chunked_cross_entropy_forward_backward, unchunked_cross_entropy_reference,
};
pub use ops::{LoraRef, Op, SavedTensorId};
pub use optim::{
    AdamWConfig, AdamWOptimizer, AdamWParamState, DEFAULT_ADAMW_BETA1, DEFAULT_ADAMW_BETA2,
    DEFAULT_ADAMW_EPS, DEFAULT_ADAMW_WEIGHT_DECAY, DEFAULT_MAX_GRAD_NORM,
    ERR_ACCUMULATOR_SHAPE_MISMATCH, ERR_ADAMW_INVALID_ARGS, JobSeededRng, LrSchedule,
    MIN_CLIP_DENOM_EPS, MicroBatchAccumulator, adamw_step_fused, adamw_step_unfused_reference,
    clip_gradients_by_global_norm, compute_global_grad_norm,
};
pub use param_filter::*;
pub use prerouter_trainer::{
    DEFAULT_LOOKAHEAD_DISTANCE, LookaheadRecallReport, MAX_LOOKAHEAD_DISTANCE,
    MIN_LOOKAHEAD_DISTANCE, PrerouterTrainReceipt, PrerouterTrainRequest, RoutingTraceExample,
    TrainablePrerouterHead, evaluate_heads_on_traces,
    evaluate_lookahead_recall_against_prefetch_depth, gelu_erf_backward_scalar,
    multi_label_bce_loss_and_grad, pair_lookahead_traces, read_routing_traces_from_token_bin,
    train_prerouter_heads, write_routing_traces_to_token_bin,
};
pub use pretrain::{
    PretrainArchPreset, PretrainJobReceipt, PretrainJobRequest, PretrainLayer, PretrainModelState,
    PretrainMoeExpert, accumulate_causal_prefix_grad, causal_prefix_context, plan_pretrain_job,
    run_pretrain_job,
};
pub use saved::{ERR_SAVED_TENSOR_NOT_FOUND, SavedBackingStorage, SavedTensors};
pub use student::{
    DESKTOP_MIN_STUDENT_HOST_BUDGET_BYTES, DistilStudentLayer, DistilStudentModel,
    HF_CONFIG_JSON_FILENAME, STUDENT_SAFETENSORS_FILENAME, StudentHfConfig, StudentInitScheme,
    StudentScratchRequest, plan_student_from_scratch,
};
pub use studio::*;
pub use tape::{BackwardExecutionReport, Node, RecomputeSegment, Tape};
pub use trainer::{
    DEFAULT_TINY_RMS_EPS, FrozenLinear4Bit, LoraAdapterGradients, TinyCpuTrainer, TinyLayerWeights,
    TinyTrainConfig, TrainableLoraAdapter, readback_f32_slice_via_async_seam,
    readback_step_loss_and_grad_norm,
};

pub mod moe_lomo_trainer;
pub use moe_lomo_trainer::*;

pub mod os_system_teacher;
pub mod os_system_teacher_trainer;
pub use os_system_teacher::{
    ANDROID_AICORE_DEFAULT_CONTEXT_TOKENS, CompletionTokenizerFn, DEFAULT_OS_TEACHER_MAX_TOKENS,
    DEFAULT_OS_TEACHER_TEMPERATURE, IOS_FOUNDATION_MODELS_DEFAULT_CONTEXT_TOKENS,
    OS_TEACHER_JUDGE_JSON_SCHEMA, OS_TEACHER_SFT_JSONL_FILENAME, OsLocalModelBridge,
    OsLocalModelRuntimeKind, OsModelAvailability, OsModelUnavailableReason, OsSystemTeacherTrainer,
    OsTeacherCompletion, OsTeacherDistilStrategy, OsTeacherError, OsTeacherGenerateRequest,
    OsTeacherJudgeVerdict, OsTeacherPromptItem, OsTeacherResourcePlan, OsTeacherTrainReceipt,
    SharedOsLocalModelBridge, build_os_teacher_judge_request, build_os_teacher_sft_example,
    format_os_teacher_completions_as_jsonl, parse_os_teacher_judge_verdict,
    plan_os_teacher_training_job, write_os_teacher_jsonl_file,
};

pub mod trajectory_curator;

/// Clamps `n` to `u32::MAX` and returns its little-endian 4-byte representation (`L177.A.2`).
#[must_use]
pub(crate) fn usize_clamped_u32_le_bytes(n: usize) -> [u8; 4] {
    u32::try_from(n).map_or(u32::MAX.to_le_bytes(), u32::to_le_bytes)
}

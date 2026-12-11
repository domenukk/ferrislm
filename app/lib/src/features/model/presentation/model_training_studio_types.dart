import 'package:flutter/material.dart';

import 'widgets/onboarding_svg_icons.dart';

/// Centralized constants for the On-Device Training, Post-Training & Teacher-Student Studio.
abstract final class ModelTrainingStudioConstants {
  static const String studioTitle = 'Training Studio';
  static const String startJobButtonLabel = 'Start Training';
  static const int defaultHostBudgetBytes = 6 * 1024 * 1024 * 1024;
  static const int postTrainScratchQuotaBytes = 1024 * 1024;
  static const String webUnsupportedErrorCode = 'TRAINING_UNSUPPORTED_ON_WEB';
  static const String webUnsupportedMessage =
      'On-device training is not supported in browser builds; run the CLI command on a native desktop or server host.';
}

/// Strongly-typed error raised when training execution is invoked on an unsupported Web target (`L181.D`).
final class TrainingUnsupportedOnWebException implements Exception {
  final String workflow;
  final String code;
  final String message;

  const TrainingUnsupportedOnWebException({
    required this.workflow,
    this.code = ModelTrainingStudioConstants.webUnsupportedErrorCode,
    this.message = ModelTrainingStudioConstants.webUnsupportedMessage,
  });

  @override
  String toString() => '$code ($workflow): $message';
}

/// Strongly-typed enhanced enum for the 4 Studio workflows (`docs/design/training_and_quant.md` §9).
enum TrainingStudioWorkflowTab {
  postTrainChats(
    id: 'post_train_chats',
    label: 'Post-Train from Chats',
    shortLabel: 'Chat Post-Train',
    compactLabel: 'Post-Train',
    icon: Icons.forum_outlined,
    svgGlyph: OnboardingSvgGlyph.reasoningSpark,
    cliCommand: 'flm finetune --from-conversations',
    description:
        'Train a personalized adapter from verified tool runs, accepted code diffs, or preferred conversation branches.',
  ),
  teacherStudentDistil(
    id: 'teacher_student_distil',
    label: 'Teacher → Student Lab',
    shortLabel: 'Teacher → Student',
    compactLabel: 'Distill',
    icon: Icons.school_outlined,
    svgGlyph: OnboardingSvgGlyph.moeRouter,
    cliCommand: 'flm distil',
    description:
        'Two-phase on-device distillation: caches top-K teacher logits to disk, then aligns a fast student model.',
  ),
  fineTuneCheckpoint(
    id: 'fine_tune_checkpoint',
    label: 'Fine-Tune (QLoRA / MoE / LOMO)',
    shortLabel: 'Fine-Tune',
    compactLabel: 'Fine-Tune',
    icon: Icons.tune_rounded,
    svgGlyph: OnboardingSvgGlyph.slidersTune,
    cliCommand: 'flm finetune',
    description:
        'Fine-tune 4-bit checkpoints using attention QLoRA, sparse MoE expert adapters, or layer-streamed LOMO.',
  ),
  pretrainFromScratch(
    id: 'pretrain_from_scratch',
    label: 'Pre-Train from Scratch',
    shortLabel: 'Pre-Train',
    compactLabel: 'Pre-Train',
    icon: Icons.auto_awesome_mosaic_outlined,
    svgGlyph: OnboardingSvgGlyph.modelsCube,
    cliCommand: 'flm pretrain',
    description:
        'Initialize a compact dense or MoE checkpoint and pre-train on local workspace corpora.',
  );

  final String id;
  final String label;
  final String shortLabel;
  final String compactLabel;
  final IconData icon;
  final OnboardingSvgGlyph svgGlyph;
  final String cliCommand;
  final String description;

  const TrainingStudioWorkflowTab({
    required this.id,
    required this.label,
    required this.shortLabel,
    required this.compactLabel,
    required this.icon,
    required this.svgGlyph,
    required this.cliCommand,
    required this.description,
  });
}

/// Strongly-typed enhanced enum for `ParamFilterMode` (`llama.cpp` `llama_opt_param_filter` synthesis).
enum ParamFilterPreset {
  attentionAndRouterLora(
    id: 'attn-router-lora',
    label: 'Resident Attention + Router QLoRA',
    subtitle:
        'Trains LoRA adapters on attention projections, shared experts, and MoE router gates.',
    hostRamMultiplierMb: 180,
    vramMultiplierMb: 240,
  ),
  sparseActiveExpertLora(
    id: 'sparse-expert-lora',
    label: 'Sparse Active-Expert MoE QLoRA',
    subtitle:
        'Pages per-expert LoRA adapters only for routed experts active in the micro-batch.',
    hostRamMultiplierMb: 340,
    vramMultiplierMb: 420,
  ),
  layerStreamedLomo(
    id: 'lomo-full',
    label: 'Layer-Streamed Full-Param (LOMO / GaLore)',
    subtitle:
        'Streams gradients and optimizer steps one layer at a time into a delta overlay.',
    hostRamMultiplierMb: 680,
    vramMultiplierMb: 860,
  );

  final String id;
  final String label;
  final String subtitle;
  final int hostRamMultiplierMb;
  final int vramMultiplierMb;

  const ParamFilterPreset({
    required this.id,
    required this.label,
    required this.subtitle,
    required this.hostRamMultiplierMb,
    required this.vramMultiplierMb,
  });
}

/// Strongly-typed enhanced enum for conversation trajectory post-training curation.
enum ConversationPostTrainFilter {
  passingToolAndDiffs(
    id: 'passing_tools_diffs',
    label: 'Passing Tool Runs & Accepted Code Diffs (SFT)',
    subtitle:
        'Loss masked to assistant completions & verified tool calls across conversation history',
    modeFlag: 'sft',
  ),
  ensembleWinnersOrpo(
    id: 'ensemble_winners_orpo',
    label: 'Ensemble Split-Turn Winners vs. Rejected Branches (ORPO / DPO)',
    subtitle:
        'Preference pairs from regenerated turns & branch comparisons • Frozen 4-bit base acts as reference policy',
    modeFlag: 'orpo',
  ),
  starredConversations(
    id: 'starred_turns',
    label: 'Starred & Pinned Workspace Trajectories (SFT)',
    subtitle:
        'Curated turns harvested from starred & pinned workspace trajectories',
    modeFlag: 'sft',
  );

  final String id;
  final String label;
  final String subtitle;
  final String modeFlag;

  const ConversationPostTrainFilter({
    required this.id,
    required this.label,
    required this.subtitle,
    required this.modeFlag,
  });
}

/// Strongly-typed enhanced enum for from-scratch student/pre-training architectures.
enum ScratchPretrainPreset {
  nano15mDense(
    id: 'nano-15m',
    label: 'Nano-15M Dense (6L × 384D, GQA)',
    subtitle:
        'Ultra-fast domain specialist / speculative draft model • ~94 MB peak training RAM',
    paramCountMillions: 15,
    hostRamMb: 94,
    vramMb: 128,
  ),
  microMoe120m(
    id: 'micro-moe-120m',
    label: 'Micro-MoE 120M-A28M (8L × 512D, 8 Experts Top-2)',
    subtitle:
        'Sparse MoE student with lookahead prerouter heads • ~310 MB peak training RAM',
    paramCountMillions: 120,
    hostRamMb: 310,
    vramMb: 420,
  ),
  compact350mDense(
    id: 'compact-350m',
    label: 'Compact-350M Dense (16L × 1024D, MLA)',
    subtitle:
        'Desktop resident code & reasoning student • ~890 MB peak training RAM',
    paramCountMillions: 350,
    hostRamMb: 890,
    vramMb: 1120,
  );

  final String id;
  final String label;
  final String subtitle;
  final int paramCountMillions;
  final int hostRamMb;
  final int vramMb;

  const ScratchPretrainPreset({
    required this.id,
    required this.label,
    required this.subtitle,
    required this.paramCountMillions,
    required this.hostRamMb,
    required this.vramMb,
  });
}

/// Strongly-typed enhanced enum for on-device and cloud Teacher models.
enum TeacherModelPreset {
  edge035b(
    id: 'edge0-35b',
    label: '35B-A3B Streamed MoE (On-Device Teacher)',
  ),
  edge08b(
    id: 'edge0-8b',
    label: '8B-A1B MoE (On-Device Teacher)',
  ),
  qwen330bA3b(
    id: 'qwen3-30b-a3b-moe-q4_0.flm',
    label: 'Qwen3-30B-A3B Streamed MoE (On-Device Teacher)',
  ),
  gemma4E4b(
    id: 'gemma-4-e4b',
    label: 'Gemma-4-E4B Dense (On-Device Teacher)',
  ),
  cloudFrontierTeacher(
    id: 'cloud-frontier-teacher',
    label: 'Frontier Cloud Teacher (Cloud Large tier)',
  );

  final String id;
  final String label;

  const TeacherModelPreset({
    required this.id,
    required this.label,
  });
}

/// Strongly-typed enhanced enum for Teacher -> Student distillation targets.
enum SpeculativeDistilTargetPreset {
  fullStudentModel(
    id: 'student_model',
    label: 'Full Student Model Distillation',
    subtitle:
        'Distill sparse top-K logits into a fast standalone student model.',
  ),
  dsparkBlockDiffusionSidecar(
    id: 'dspark',
    label: 'Draft Model (Block Diffusion)',
    subtitle:
        'Train a compact 2-layer block-diffusion draft model with shared vocabulary.',
  ),
  mtpMultiTokenHead(
    id: 'mtp',
    label: 'Multi-Token Prediction Head',
    subtitle:
        'Train a 1-layer multi-token prediction head on the frozen base model.',
  );

  final String id;
  final String label;
  final String subtitle;

  const SpeculativeDistilTargetPreset({
    required this.id,
    required this.label,
    required this.subtitle,
  });
}

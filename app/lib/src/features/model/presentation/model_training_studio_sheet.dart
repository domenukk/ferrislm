import 'dart:async';

import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/notifications/modal_gate.dart';
import '../../../core/utils/formatting_utils.dart';
import '../../../rust/api/training.dart';
import '../models/model_item.dart';
import '../providers/model_manager_provider.dart';
import 'model_training_studio_types.dart';
import 'teacher_student_distil_section.dart';
import 'training_studio_resource_plan_card.dart';
import 'widgets/training_finetune_card.dart';
import 'widgets/training_post_train_chats_card.dart';
import 'widgets/training_pretrain_card.dart';
import 'widgets/training_studio_bottom_bar.dart';
import 'widgets/training_studio_header.dart';
import 'widgets/training_studio_workflow_tabs.dart';

export 'model_training_studio_types.dart';
export 'param_filter_selector.dart';
export 'teacher_student_distil_section.dart';
export 'training_studio_resource_plan_card.dart';
export 'widgets/training_finetune_card.dart';
export 'widgets/training_post_train_chats_card.dart';
export 'widgets/training_pretrain_card.dart';
export 'widgets/training_studio_bottom_bar.dart';
export 'widgets/training_studio_header.dart';
export 'widgets/training_studio_workflow_tabs.dart';

/// Opens the On-Device Training, Post-Training & Teacher-Student Studio modal sheet.
Future<void> showModelTrainingStudioSheet(
  BuildContext context, {
  String? initialModelId,
  TrainingStudioWorkflowTab initialTab =
      TrainingStudioWorkflowTab.postTrainChats,
}) {
  return ModalGate.show<void>(
    context: context,
    builder: (BuildContext ctx) => Align(
      alignment: Alignment.bottomCenter,
      child: DraggableScrollableSheet(
        initialChildSize: 0.88,
        minChildSize: 0.60,
        maxChildSize: 0.96,
        expand: false,
        builder: (BuildContext context, ScrollController scrollController) {
          return ModelTrainingStudioSheet(
            initialModelId: initialModelId,
            initialTab: initialTab,
            scrollController: scrollController,
          );
        },
      ),
    ),
  );
}

/// Typed exception thrown when training studio execution is invoked in browser WASM
/// or when native `flm-train` FFI is uninitialized (`L181.D`).
final class TrainingStudioUnavailableException extends UnsupportedError {
  TrainingStudioUnavailableException(super.message);
}

/// Dispatches a training studio job to the native Rust FFI engine, failing loudly with
/// [TrainingUnsupportedOnWebException] on Web targets instead of fabricating receipts (`L181.D`).
Future<TrainingStudioJobReceiptDto> dispatchTrainingStudioJob(
  TrainingStudioJobRequestDto req, {
  bool? isWebOverride,
}) async {
  final bool effectiveIsWeb = isWebOverride ?? kIsWeb;
  if (effectiveIsWeb && TrainingStudioFfiBindings.active == null) {
    throw TrainingUnsupportedOnWebException(workflow: req.workflow);
  }
  return startTrainingStudioJob(req: req);
}

/// Interactive Studio sheet for Post-Training from Recent Chats, Teacher -> Student
/// Distillation, ParamFilter Fine-Tuning (QLoRA / Sparse MoE / LOMO), and Pre-Training.
class ModelTrainingStudioSheet extends ConsumerStatefulWidget {
  static const String webTrainingUnsupportedMessage =
      'On-device model training is unsupported in browser WebGPU/WASM builds. Run training workflows on desktop, mobile, or CLI (`flm train`).';

  final String? initialModelId;
  final TrainingStudioWorkflowTab initialTab;
  final ScrollController? scrollController;
  final bool? debugIsWebOverride;
  final bool? isWebOverride;

  const ModelTrainingStudioSheet({
    super.key,
    this.initialModelId,
    this.initialTab = TrainingStudioWorkflowTab.postTrainChats,
    this.scrollController,
    this.debugIsWebOverride,
    this.isWebOverride,
  });

  @override
  ConsumerState<ModelTrainingStudioSheet> createState() =>
      _ModelTrainingStudioSheetState();
}

class _ModelTrainingStudioSheetState
    extends ConsumerState<ModelTrainingStudioSheet> {
  late TrainingStudioWorkflowTab _activeTab;
  late String _selectedModelId;
  TeacherModelPreset _selectedTeacher = TeacherModelPreset.edge035b;
  SpeculativeDistilTargetPreset _distilTarget =
      SpeculativeDistilTargetPreset.fullStudentModel;
  ParamFilterPreset _paramFilter = ParamFilterPreset.attentionAndRouterLora;
  ConversationPostTrainFilter _chatFilter =
      ConversationPostTrainFilter.passingToolAndDiffs;
  ScratchPretrainPreset _pretrainPreset = ScratchPretrainPreset.microMoe120m;
  int _loraRank = 16;
  final int _seqLen = 1024;
  int _teacherTopK = 128;
  double _klBlendAlpha = 0.70;
  String? _jobStatusBanner;
  TrainingStudioPlanDto? _latestFfiPlan;
  String? _latestFfiPlanModelId;
  int _planRequestGeneration = 0;

  @override
  void initState() {
    super.initState();
    _activeTab = widget.initialTab;
    final ModelManagerState initialModels = ref.read(modelManagerProvider);
    _selectedModelId = widget.initialModelId ??
        initialModels.activeModelOrNull?.id ??
        (initialModels.models.isNotEmpty
            ? initialModels.models.first.id
            : 'qwen3.5-0.8b');
    unawaited(_refreshResourcePlan());
  }

  TrainingStudioJobRequestDto _buildRequestDto() {
    final String outputPath = switch (_activeTab) {
      TrainingStudioWorkflowTab.postTrainChats =>
        'adapters/${_selectedModelId}_${_chatFilter.modeFlag}.safetensors',
      TrainingStudioWorkflowTab.teacherStudentDistil => switch (_distilTarget) {
          SpeculativeDistilTargetPreset.fullStudentModel =>
            'models/${_selectedModelId}_distilled.flm',
          SpeculativeDistilTargetPreset.dsparkBlockDiffusionSidecar =>
            'models/${_selectedModelId}_dspark.safetensors',
          SpeculativeDistilTargetPreset.mtpMultiTokenHead =>
            'models/${_selectedModelId}_mtp.safetensors',
        },
      TrainingStudioWorkflowTab.fineTuneCheckpoint =>
        'adapters/${_selectedModelId}_lora.safetensors',
      TrainingStudioWorkflowTab.pretrainFromScratch =>
        'models/${_pretrainPreset.id}-custom.flm',
    };
    return TrainingStudioJobRequestDto(
      workflow: _activeTab.id,
      modelId: _selectedModelId,
      teacherModelId: _selectedTeacher.id,
      paramFilter: _paramFilter.id,
      postTrainFilter: _chatFilter.id,
      postTrainMode: _chatFilter.modeFlag,
      pretrainArch: _pretrainPreset.id,
      loraRank: _loraRank,
      seqLen: _seqLen,
      teacherTopK: _teacherTopK,
      klBlendAlpha: _klBlendAlpha,
      steps: _activeTab == TrainingStudioWorkflowTab.pretrainFromScratch
          ? 2000
          : 8,
      outputPath: outputPath,
    );
  }

  static const String _rustLibNotInitializedSubstring =
      'RustLib is not initialized';
  static const String _nativeBackendUnavailableMessage =
      'Native Rust training runtime is not initialized; run the CLI command or initialize the native engine.';

  bool get _isWebTarget =>
      widget.debugIsWebOverride ?? widget.isWebOverride ?? kIsWeb;

  bool get _isWebUnsupported =>
      _isWebTarget && TrainingStudioFfiBindings.active == null;

  TrainingStudioPlanDto _buildWebUnsupportedPlan(
    TrainingStudioJobRequestDto req,
  ) {
    final TrainingStudioPlanDto estimate = evaluateTrainingStudioPlanSync(req);
    return TrainingStudioPlanDto(
      workflow: req.workflow,
      admitted: false,
      refusalReason: ModelTrainingStudioSheet.webTrainingUnsupportedMessage,
      hostPeakBytes: estimate.hostPeakBytes,
      devicePeakBytes: estimate.devicePeakBytes,
      scratchDiskBytes: estimate.scratchDiskBytes,
      teacherBytesPerPosition: estimate.teacherBytesPerPosition,
      cliCommandPreview: estimate.cliCommandPreview,
      summaryBadge: 'UNSUPPORTED ON WEB',
    );
  }

  Future<void> _refreshResourcePlan() async {
    final int gen = ++_planRequestGeneration;
    final TrainingStudioJobRequestDto req = _buildRequestDto();
    if (_isWebUnsupported) {
      if (mounted && gen == _planRequestGeneration) {
        setState(() {
          _latestFfiPlan = _buildWebUnsupportedPlan(req);
          _latestFfiPlanModelId = req.modelId;
          _jobStatusBanner ??=
              ModelTrainingStudioSheet.webTrainingUnsupportedMessage;
        });
      }
      return;
    }
    try {
      final TrainingStudioPlanDto plan = await planTrainingStudioJob(req: req);
      if (!mounted || gen != _planRequestGeneration) {
        return;
      }
      setState(() {
        _latestFfiPlan = plan;
        _latestFfiPlanModelId = req.modelId;
      });
    } on Object catch (err) {
      debugPrint(
        '[ModelTrainingStudioSheet] planTrainingStudioJob failed: $err',
      );
      if (mounted && gen == _planRequestGeneration) {
        final TrainingStudioPlanDto estimate =
            evaluateTrainingStudioPlanSync(req);
        setState(() {
          _latestFfiPlan = estimate;
          _latestFfiPlanModelId = req.modelId;
        });
      }
    }
  }

  void _updateStudioConfig(VoidCallback update) {
    setState(() {
      update();
      _latestFfiPlan = null;
      _latestFfiPlanModelId = null;
    });
    unawaited(_refreshResourcePlan());
  }

  void _applyReceiptBanner(TrainingStudioJobReceiptDto receipt) {
    final plan = _computeResourcePlan();
    if (!plan.admitted || receipt.status == 'refused') {
      _jobStatusBanner =
          'Training job refused: ${plan.refusalReason ?? receipt.message}';
      return;
    }
    final String targetDesc =
        _activeTab == TrainingStudioWorkflowTab.pretrainFromScratch
            ? _pretrainPreset.id
            : _selectedModelId;
    _jobStatusBanner =
        '${receipt.message} ($targetDesc → ${receipt.outputPath} · ${FormattingUtils.formatBytes(receipt.estimatedPeakMemoryBytes)} peak RAM)';
  }

  Future<void> _startTrainingJob() async {
    final TrainingStudioJobRequestDto req = _buildRequestDto();
    try {
      final TrainingStudioJobReceiptDto receipt =
          await dispatchTrainingStudioJob(
        req,
        isWebOverride: _isWebTarget,
      );
      if (!mounted) {
        return;
      }
      setState(() {
        _applyReceiptBanner(receipt);
      });
    } on TrainingUnsupportedOnWebException catch (err, st) {
      debugPrint(
        '[ModelTrainingStudioSheet] Training unsupported on Web: $err\n$st',
      );
      if (!mounted) {
        return;
      }
      setState(() {
        _jobStatusBanner = 'Training job refused: ${err.message}';
      });
    } on Object catch (err, st) {
      debugPrint(
        '[ModelTrainingStudioSheet] startTrainingStudioJob failed: $err\n$st',
      );
      if (!mounted) {
        return;
      }
      final String detail = ((err is StateError || err is UnsupportedError) &&
              err.toString().contains(_rustLibNotInitializedSubstring))
          ? _nativeBackendUnavailableMessage
          : err.toString();
      setState(() {
        _jobStatusBanner = 'Training job refused: $detail';
      });
    }
  }

  ({
    int hostPeakBytes,
    int devicePeakBytes,
    int scratchDiskBytes,
    bool admitted,
    String? refusalReason,
    String cliPreview,
  }) _computeResourcePlan() {
    final TrainingStudioJobRequestDto req = _buildRequestDto();
    final TrainingStudioPlanDto basePlan = _isWebUnsupported
        ? _buildWebUnsupportedPlan(req)
        : ((_latestFfiPlan != null &&
                _latestFfiPlan!.workflow == req.workflow &&
                _latestFfiPlanModelId == req.modelId)
            ? _latestFfiPlan!
            : evaluateTrainingStudioPlanSync(req));
    final String cliPreview =
        _activeTab == TrainingStudioWorkflowTab.teacherStudentDistil
            ? switch (_distilTarget) {
                SpeculativeDistilTargetPreset.fullStudentModel =>
                  basePlan.cliCommandPreview,
                SpeculativeDistilTargetPreset.dsparkBlockDiffusionSidecar =>
                  'flm train-head --mode dspark --block-size 7 --out models/${_selectedModelId}_dspark.safetensors',
                SpeculativeDistilTargetPreset.mtpMultiTokenHead =>
                  'flm train-head --mode mtp --block-size 2 --out models/${_selectedModelId}_mtp.safetensors',
              }
            : basePlan.cliCommandPreview;
    return (
      hostPeakBytes: basePlan.hostPeakBytes,
      devicePeakBytes: basePlan.devicePeakBytes,
      scratchDiskBytes: basePlan.scratchDiskBytes,
      admitted: basePlan.admitted,
      refusalReason: basePlan.refusalReason,
      cliPreview: cliPreview,
    );
  }

  Widget _buildActiveWorkflowSection() {
    return switch (_activeTab) {
      TrainingStudioWorkflowTab.postTrainChats => TrainingPostTrainChatsCard(
          selectedChatFilter: _chatFilter,
          onChatFilterChanged: (ConversationPostTrainFilter next) {
            _updateStudioConfig(() => _chatFilter = next);
          },
          selectedParamFilter: _paramFilter,
          onParamFilterChanged: (ParamFilterPreset next) {
            _updateStudioConfig(() => _paramFilter = next);
          },
        ),
      TrainingStudioWorkflowTab.teacherStudentDistil =>
        TeacherStudentDistilSection(
          selectedTeacher: _selectedTeacher,
          distilTarget: _distilTarget,
          teacherTopK: _teacherTopK,
          klBlendAlpha: _klBlendAlpha,
          onTeacherChanged: (TeacherModelPreset next) {
            _updateStudioConfig(() => _selectedTeacher = next);
          },
          onDistilTargetChanged: (SpeculativeDistilTargetPreset next) {
            _updateStudioConfig(() => _distilTarget = next);
          },
          onTopKChanged: (int next) {
            _updateStudioConfig(() => _teacherTopK = next);
          },
          onKlAlphaChanged: (double next) {
            _updateStudioConfig(() => _klBlendAlpha = next);
          },
        ),
      TrainingStudioWorkflowTab.fineTuneCheckpoint => TrainingFineTuneCard(
          selectedParamFilter: _paramFilter,
          onParamFilterChanged: (ParamFilterPreset next) {
            _updateStudioConfig(() => _paramFilter = next);
          },
          loraRank: _loraRank,
          onLoraRankChanged: (int next) {
            _updateStudioConfig(() => _loraRank = next);
          },
          seqLen: _seqLen,
        ),
      TrainingStudioWorkflowTab.pretrainFromScratch => TrainingPretrainCard(
          selectedPreset: _pretrainPreset,
          onPresetChanged: (ScratchPretrainPreset next) {
            _updateStudioConfig(() => _pretrainPreset = next);
          },
        ),
    };
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ModelManagerState modelState = ref.watch(modelManagerProvider);
    final List<ModelItem> models = modelState.models;
    if (widget.initialModelId == null &&
        models.isNotEmpty &&
        !models.any((ModelItem m) => m.id == _selectedModelId)) {
      _selectedModelId = modelState.activeModelOrNull?.id ?? models.first.id;
      _latestFfiPlan = null;
      _latestFfiPlanModelId = null;
    }
    final plan = _computeResourcePlan();
    final bool isCompact =
        MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;

    return Material(
      key: const Key('model_training_studio_sheet'),
      color: theme.colorScheme.surface,
      borderRadius: const BorderRadius.vertical(top: Radius.circular(20.0)),
      clipBehavior: Clip.antiAlias,
      child: Column(
        children: <Widget>[
          TrainingStudioHeader(
            isCompact: isCompact,
            onClose: () => Navigator.of(context).pop(),
          ),
          TrainingStudioWorkflowTabs(
            activeTab: _activeTab,
            isCompact: isCompact,
            onTabSelected: (TrainingStudioWorkflowTab tab) {
              _updateStudioConfig(() {
                _activeTab = tab;
                _jobStatusBanner = null;
              });
            },
          ),
          const Divider(height: 10.0),
          Expanded(
            child: SingleChildScrollView(
              controller: widget.scrollController,
              padding: const EdgeInsets.fromLTRB(
                LayoutConstants.spacingLarge,
                LayoutConstants.spacingSmall,
                LayoutConstants.spacingLarge,
                16.0,
              ),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: <Widget>[
                  if (_jobStatusBanner != null)
                    TrainingStudioStatusBanner(
                      statusMessage: _jobStatusBanner!,
                    ),
                  TrainingStudioWorkflowDescriptionCard(activeTab: _activeTab),
                  const SizedBox(height: 12.0),
                  if (models.isNotEmpty) ...<Widget>[
                    _buildTargetModelDropdown(models),
                    const SizedBox(height: 12.0),
                  ],
                  _buildActiveWorkflowSection(),
                  const SizedBox(height: 12.0),
                  TrainingStudioResourcePlanCard(plan: plan),
                  const SizedBox(height: 12.0),
                ],
              ),
            ),
          ),
          TrainingStudioBottomBar(
            isAdmitted: plan.admitted || _isWebUnsupported,
            onStartJob: _startTrainingJob,
          ),
        ],
      ),
    );
  }

  Widget _buildTargetModelDropdown(List<ModelItem> models) {
    return DropdownButtonFormField<String>(
      isExpanded: true,
      value: _selectedModelId,
      decoration: const InputDecoration(
        labelText: 'Target Student / Base Checkpoint',
        isDense: true,
      ),
      items: <DropdownMenuItem<String>>[
        if (!models.any((ModelItem m) => m.id == _selectedModelId))
          DropdownMenuItem<String>(
            value: _selectedModelId,
            child: Text(
              _selectedModelId,
              overflow: TextOverflow.ellipsis,
            ),
          ),
        ...models.map(
          (ModelItem m) => DropdownMenuItem<String>(
            value: m.id,
            child: Text(
              m.name.trim().toLowerCase() == m.id.trim().toLowerCase()
                  ? m.name
                  : '${m.name} (${m.id})',
              overflow: TextOverflow.ellipsis,
            ),
          ),
        ),
      ],
      onChanged: (String? v) {
        if (v != null) {
          _updateStudioConfig(() => _selectedModelId = v);
        }
      },
    );
  }
}

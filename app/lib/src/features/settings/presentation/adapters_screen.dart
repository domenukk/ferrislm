import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/notifications/notification_coordinator.dart';
import '../../../rust/api/session.dart';
import '../../../rust/api/training.dart';
import '../../model/presentation/model_training_studio_sheet.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';

/// Centralized UI labels and numeric formatting constants for [AdaptersScreen].
abstract final class AdaptersScreenConstants {
  static const String startFinetuneLabel = 'Start Fine-Tuning';
  static const String activateButtonLabel = 'Activate for Conversation';
  static const String deactivateButtonLabel = 'Deactivate';
  static const String installedAdaptersTitle = 'Installed Adapters';
  static const String emptyAdaptersNotice =
      'No adapters installed yet. Import an adapter or start a fine-tuning job below.';
  static const String newFinetuneTitle = 'New QLoRA Fine-Tuning Job';
  static const String admittedLabel = 'Admission: Ready';
  static const String pendingAdmissionLabel =
      'Admission: Pending pre-flight check';
  static const String pendingAdmissionSubtitle =
      'App Memory Peak, GPU Peak, and Scratch Disk are estimated from model metadata before starting.';
  static const String defaultRefusalReason = 'Limit Exceeded';
  static const String adapterActivateErrorPrefix =
      'Failed to activate adapter: ';
  static const String adapterDeactivateErrorPrefix =
      'Failed to deactivate adapter: ';
  static const String finetuneErrorPrefix = 'Fine-tuning failed: ';
  static const int bytesPerMib = 1024 * 1024;
  static const List<FontFeature> tabularFigures = <FontFeature>[
    FontFeature.tabularFigures(),
  ];
}

/// Metadata for a discovered PEFT or legacy LoRA adapter displayed on the Adapters screen (`L74.D.4`).
class AdapterItemViewModel {
  const AdapterItemViewModel({
    required this.name,
    required this.path,
    required this.rank,
    required this.scale,
    required this.sha256HexPrefix,
    this.isActiveForConversation = false,
  });

  final String name;
  final String path;
  final int rank;
  final double scale;
  final String sha256HexPrefix;
  final bool isActiveForConversation;

  AdapterItemViewModel copyWith({bool? isActiveForConversation}) {
    return AdapterItemViewModel(
      name: name,
      path: path,
      rank: rank,
      scale: scale,
      sha256HexPrefix: sha256HexPrefix,
      isActiveForConversation:
          isActiveForConversation ?? this.isActiveForConversation,
    );
  }
}

/// Pre-flight `ResourcePlan` preview shown on the Finetune Job Form (`L74.0.1`, `L74.D.4`).
class FinetunePlanPreview {
  const FinetunePlanPreview({
    required this.admitted,
    required this.hostBytesPeak,
    required this.deviceBytesPeak,
    required this.scratchDiskBytes,
    this.refusalReason,
  });

  final bool admitted;
  final int hostBytesPeak;
  final int deviceBytesPeak;
  final int scratchDiskBytes;
  final String? refusalReason;
}

/// Flutter "Adapters" screen (`docs/design/training_and_quant.md` §4.9, `L74.D.4`, `L139.A.2`):
/// 1. Lists installed PEFT and legacy LoRA adapters (`adapter_model.safetensors` + `adapter_config.json`).
/// 2. Activates or deactivates an adapter for the current conversation (updating `RadixKvCache` adapter identity via FFI).
/// 3. Starts a durable `ExecutionClass::TrainLora` fine-tuning job from a form that displays the pre-flight `ResourcePlan`.
class AdaptersScreen extends StatefulWidget {
  const AdaptersScreen({
    super.key,
    this.conversationId = 'default_conversation',
    this.initialAdapters = const <AdapterItemViewModel>[],
    this.initialPlanPreview,
    this.initialBaseCheckpoint = '',
    this.initialDatasetJsonl = '',
    this.onActivateAdapter,
    this.onDeactivateAdapter,
    this.onStartFinetuneJob,
  });

  final String conversationId;
  final List<AdapterItemViewModel> initialAdapters;
  final FinetunePlanPreview? initialPlanPreview;
  final String initialBaseCheckpoint;
  final String initialDatasetJsonl;
  final void Function(String adapterPath)? onActivateAdapter;
  final VoidCallback? onDeactivateAdapter;
  final void Function({
    required String baseCheckpoint,
    required String datasetJsonl,
    required int rank,
    required double alpha,
    required int steps,
  })? onStartFinetuneJob;

  @override
  State<AdaptersScreen> createState() => _AdaptersScreenState();
}

class _AdaptersScreenState extends State<AdaptersScreen> {
  static const List<int> _kRankOptions = <int>[8, 16, 32, 64];
  static const List<double> _kAlphaOptions = <double>[16.0, 32.0, 64.0];
  static const List<int> _kStepsOptions = <int>[8, 16, 32, 64];

  late final TextEditingController _baseController = TextEditingController(
    text: widget.initialBaseCheckpoint,
  );
  late final TextEditingController _dataController = TextEditingController(
    text: widget.initialDatasetJsonl,
  );
  late List<AdapterItemViewModel> _adapters =
      List<AdapterItemViewModel>.from(widget.initialAdapters);
  late FinetunePlanPreview? _planPreview = widget.initialPlanPreview;
  String? _finetuneJobStatusBanner;
  String? _adapterErrorMessage;
  int _rank = 16;
  double _alpha = 32.0;
  int _steps = 8;

  @override
  void initState() {
    super.initState();
    _baseController.addListener(_onFormChanged);
    _dataController.addListener(_onFormChanged);
    _loadConversationAdapterState();
    if (_planPreview == null &&
        (_baseController.text.isNotEmpty || _dataController.text.isNotEmpty)) {
      _refreshFinetunePlan();
    }
  }

  @override
  void didUpdateWidget(covariant AdaptersScreen oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.initialAdapters != oldWidget.initialAdapters) {
      _adapters = List<AdapterItemViewModel>.from(widget.initialAdapters);
    }
    if (widget.initialPlanPreview != oldWidget.initialPlanPreview) {
      _planPreview = widget.initialPlanPreview;
    }
    if (widget.conversationId != oldWidget.conversationId) {
      _loadConversationAdapterState();
    }
  }

  void _cycleRank() {
    final int idx = _kRankOptions.indexOf(_rank);
    setState(() {
      _rank = _kRankOptions[(idx + 1) % _kRankOptions.length];
    });
    _refreshFinetunePlan();
  }

  void _cycleAlpha() {
    final int idx = _kAlphaOptions.indexOf(_alpha);
    setState(() {
      _alpha = _kAlphaOptions[(idx + 1) % _kAlphaOptions.length];
    });
    _refreshFinetunePlan();
  }

  void _cycleSteps() {
    final int idx = _kStepsOptions.indexOf(_steps);
    setState(() {
      _steps = _kStepsOptions[(idx + 1) % _kStepsOptions.length];
    });
    _refreshFinetunePlan();
  }

  @override
  void dispose() {
    _baseController.removeListener(_onFormChanged);
    _dataController.removeListener(_onFormChanged);
    _baseController.dispose();
    _dataController.dispose();
    super.dispose();
  }

  LoraFinetuneRequestDto _buildFinetuneRequest() {
    final String base = _baseController.text.trim();
    return LoraFinetuneRequestDto(
      adapterName: base.isEmpty ? 'lora-adapter' : base.split('/').last,
      baseModelId: base.isEmpty ? 'qwen2.5-coder-1.5b-instruct-q4_k_m' : base,
      datasetJsonlPath: _dataController.text.trim(),
      rank: _rank,
      alpha: _alpha,
      steps: _steps,
    );
  }

  Future<void> _loadConversationAdapterState() async {
    if (!AdaptersFfiBindings.isActiveOrRustInitialized) {
      return;
    }
    try {
      final AdapterIdentity? identity = await getConversationAdapter(
        conversationId: widget.conversationId,
      );
      if (!mounted || identity == null) {
        return;
      }
      final String activeId = identity.adapterId;
      if (activeId.isEmpty) {
        return;
      }
      setState(() {
        _adapters = _adapters
            .map(
              (AdapterItemViewModel item) => item.copyWith(
                isActiveForConversation:
                    item.path == activeId || item.name == activeId,
              ),
            )
            .toList(growable: false);
      });
    } on Object catch (err) {
      debugPrint(
        '[AdaptersScreen] getConversationAdapter skipped: $err',
      );
    }
  }

  void _onFormChanged() {
    _refreshFinetunePlan();
  }

  Future<void> _refreshFinetunePlan() async {
    if (!AdaptersFfiBindings.isActiveOrRustInitialized) {
      return;
    }
    final LoraFinetuneRequestDto req = _buildFinetuneRequest();
    try {
      final LoraFinetunePlanDto dto = await planLoraFinetune(req: req);
      if (!mounted) {
        return;
      }
      setState(() {
        _planPreview = FinetunePlanPreview(
          admitted: dto.admitted,
          hostBytesPeak: dto.estimatedPeakMemoryBytes,
          deviceBytesPeak: dto.devicePeakBytes,
          scratchDiskBytes: dto.scratchDiskBytes,
          refusalReason: dto.refusalReason,
        );
      });
    } on Object catch (err) {
      debugPrint('[AdaptersScreen] planLoraFinetune failed: $err');
    }
  }

  Future<void> _handleActivateAdapter(AdapterItemViewModel item) async {
    if (AdaptersFfiBindings.isActiveOrRustInitialized ||
        widget.onActivateAdapter == null) {
      try {
        await setConversationAdapter(
          conversationId: widget.conversationId,
          adapterId: item.path,
        );
      } on Object catch (err) {
        debugPrint('[AdaptersScreen] setConversationAdapter failed: $err');
        if (!mounted) {
          return;
        }
        final String message =
            '${AdaptersScreenConstants.adapterActivateErrorPrefix}$err';
        setState(() {
          _adapterErrorMessage = message;
        });
        NotificationCoordinator.notifyFromSnackBar(
          context,
          SnackBar(content: Text(message)),
          dedupKey: 'adapter-activate-error:${item.name}',
          severity: NoticeSeverity.error,
        );
        return;
      }
    }
    widget.onActivateAdapter?.call(item.path);
    if (!mounted) {
      return;
    }
    setState(() {
      _adapterErrorMessage = null;
      _adapters = _adapters
          .map(
            (AdapterItemViewModel entry) => entry.copyWith(
              isActiveForConversation: entry.path == item.path,
            ),
          )
          .toList(growable: false);
    });
  }

  Future<void> _handleDeactivateAdapter() async {
    if (AdaptersFfiBindings.isActiveOrRustInitialized ||
        widget.onDeactivateAdapter == null) {
      try {
        await setConversationAdapter(
          conversationId: widget.conversationId,
          adapterId: null,
        );
      } on Object catch (err) {
        debugPrint(
          '[AdaptersScreen] setConversationAdapter(null) failed: $err',
        );
        if (!mounted) {
          return;
        }
        final String message =
            '${AdaptersScreenConstants.adapterDeactivateErrorPrefix}$err';
        setState(() {
          _adapterErrorMessage = message;
        });
        NotificationCoordinator.notifyFromSnackBar(
          context,
          SnackBar(content: Text(message)),
          dedupKey: 'adapter-deactivate-error',
          severity: NoticeSeverity.error,
        );
        return;
      }
    }
    widget.onDeactivateAdapter?.call();
    if (!mounted) {
      return;
    }
    setState(() {
      _adapterErrorMessage = null;
      _adapters = _adapters
          .map(
            (AdapterItemViewModel entry) =>
                entry.copyWith(isActiveForConversation: false),
          )
          .toList(growable: false);
    });
  }

  Future<void> _handleStartFinetuneJob() async {
    widget.onStartFinetuneJob?.call(
      baseCheckpoint: _baseController.text,
      datasetJsonl: _dataController.text,
      rank: _rank,
      alpha: _alpha,
      steps: _steps,
    );
    if (!AdaptersFfiBindings.isActiveOrRustInitialized) {
      return;
    }
    try {
      final LoraFinetuneJobStatusDto receipt = await startLoraFinetuneJob(
        req: _buildFinetuneRequest(),
      );
      if (!mounted) {
        return;
      }
      final bool admitted = receipt.status != 'refused';
      setState(() {
        _planPreview = FinetunePlanPreview(
          admitted: admitted,
          hostBytesPeak: receipt.estimatedPeakMemoryBytes,
          deviceBytesPeak: _planPreview?.deviceBytesPeak ?? 0,
          scratchDiskBytes: _planPreview?.scratchDiskBytes ?? 0,
          refusalReason: admitted ? null : receipt.message,
        );
        _finetuneJobStatusBanner = '${receipt.jobId}: ${receipt.message}';
      });
    } on Object catch (err, st) {
      debugPrint('[AdaptersScreen] startLoraFinetuneJob failed: $err\n$st');
      if (!mounted) {
        return;
      }
      setState(() {
        _finetuneJobStatusBanner =
            '${AdaptersScreenConstants.finetuneErrorPrefix}$err';
      });
    }
  }

  Widget _buildAdapterCard(
    BuildContext context,
    AdapterItemViewModel item, {
    required bool isCompact,
  }) {
    final Widget actionButton = item.isActiveForConversation
        ? OutlinedButton.icon(
            key: Key('deactivate_adapter_${item.name}'),
            onPressed: _handleDeactivateAdapter,
            icon: const Icon(
              Icons.check_circle_rounded,
              size: 16.0,
              color: ThemeConstants.trajectoryBadgeGreen,
            ),
            label: const Text('Deactivate'),
            style: OutlinedButton.styleFrom(
              foregroundColor: Theme.of(context).colorScheme.onSurface,
              side: BorderSide(
                color: Theme.of(context).colorScheme.outlineVariant,
              ),
            ),
          )
        : FilledButton(
            key: Key('activate_adapter_${item.name}'),
            onPressed: () => _handleActivateAdapter(item),
            child: const Text('Activate for Conversation'),
          );
    if (isCompact) {
      return Card(
        key: Key('adapter_card_${item.name}'),
        child: Padding(
          padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
              Text(
                '${item.name} (r=${item.rank}, s=${item.scale.toStringAsFixed(2)})',
                style: Theme.of(context).textTheme.bodyLarge?.copyWith(
                      fontWeight: FontWeight.w600,
                      fontFeatures: AdaptersScreenConstants.tabularFigures,
                    ),
              ),
              const SizedBox(height: 4),
              Text(
                '${item.path} • sha256:${item.sha256HexPrefix}',
                style: Theme.of(context).textTheme.bodySmall?.copyWith(
                      color: Theme.of(context).colorScheme.onSurfaceVariant,
                    ),
              ),
              const SizedBox(height: LayoutConstants.spacingSmall),
              Align(
                alignment: Alignment.centerRight,
                child: actionButton,
              ),
            ],
          ),
        ),
      );
    }
    return Card(
      key: Key('adapter_card_${item.name}'),
      child: ListTile(
        title: Text(
          '${item.name} (r=${item.rank}, s=${item.scale.toStringAsFixed(2)})',
          style: const TextStyle(
            fontFeatures: AdaptersScreenConstants.tabularFigures,
          ),
        ),
        subtitle: Text('${item.path} • sha256:${item.sha256HexPrefix}'),
        trailing: actionButton,
      ),
    );
  }

  List<Widget> _buildPlanAdmissionSummary(
    BuildContext context,
    FinetunePlanPreview? plan,
  ) {
    if (plan != null) {
      return <Widget>[
        Text(
          plan.admitted
              ? AdaptersScreenConstants.admittedLabel
              : 'Admission: Refused (${plan.refusalReason ?? AdaptersScreenConstants.defaultRefusalReason})',
          style: TextStyle(
            fontWeight: FontWeight.bold,
            color: plan.admitted
                ? ThemeConstants.trajectoryBadgeGreen
                : Theme.of(context).colorScheme.error,
          ),
        ),
        const SizedBox(height: 4),
        Text(
          'App Memory Peak: ${(plan.hostBytesPeak / AdaptersScreenConstants.bytesPerMib).toStringAsFixed(1)} MB • '
          'GPU Peak: ${(plan.deviceBytesPeak / AdaptersScreenConstants.bytesPerMib).toStringAsFixed(1)} MB • '
          'Scratch Disk: ${(plan.scratchDiskBytes / AdaptersScreenConstants.bytesPerMib).toStringAsFixed(1)} MB',
          style: const TextStyle(
            fontFeatures: AdaptersScreenConstants.tabularFigures,
          ),
        ),
      ];
    }
    return <Widget>[
      Text(
        AdaptersScreenConstants.pendingAdmissionLabel,
        style: TextStyle(
          fontWeight: FontWeight.bold,
          color: Theme.of(context).colorScheme.onSurfaceVariant,
        ),
      ),
      const SizedBox(height: 4),
      Text(
        AdaptersScreenConstants.pendingAdmissionSubtitle,
        style: Theme.of(context).textTheme.bodySmall?.copyWith(
              color: Theme.of(context).colorScheme.onSurfaceVariant,
            ),
      ),
    ];
  }

  Widget _buildFinetuneResourcePlanCard(
    BuildContext context,
    FinetunePlanPreview? plan, {
    required bool isCompact,
  }) {
    final VisualDensity? chipDensity = isCompact ? VisualDensity.compact : null;
    return Card(
      key: const Key('finetune_resource_plan_card'),
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            if (_finetuneJobStatusBanner != null)
              Container(
                key: const Key('finetune_job_status_banner'),
                padding: const EdgeInsets.all(8),
                margin: const EdgeInsets.only(bottom: 8),
                decoration: BoxDecoration(
                  color: Theme.of(context).colorScheme.primaryContainer,
                  borderRadius: BorderRadius.circular(8),
                ),
                child: Text(
                  _finetuneJobStatusBanner!,
                  style: Theme.of(context).textTheme.bodySmall?.copyWith(
                        color: Theme.of(context).colorScheme.onPrimaryContainer,
                        fontWeight: FontWeight.w600,
                      ),
                ),
              ),
            TextField(
              key: const Key('finetune_base_checkpoint_field'),
              controller: _baseController,
              decoration: InputDecoration(
                labelText: isCompact
                    ? 'Base Checkpoint (.safetensors)'
                    : 'Base Checkpoint (.safetensors / index.json)',
                hintText: 'Select or enter checkpoint path',
                isDense: true,
              ),
            ),
            const SizedBox(height: 12),
            TextField(
              key: const Key('finetune_dataset_jsonl_field'),
              controller: _dataController,
              decoration: const InputDecoration(
                labelText: 'SFT Dataset (.jsonl)',
                hintText: 'Select or enter SFT dataset path',
                isDense: true,
              ),
            ),
            const SizedBox(height: 12),
            Wrap(
              spacing: LayoutConstants.spacingSmall,
              runSpacing: LayoutConstants.spacingTiny,
              children: <Widget>[
                ActionChip(
                  key: const Key('finetune_rank_chip'),
                  visualDensity: chipDensity,
                  label: Text(
                    'Rank: $_rank',
                    style: const TextStyle(
                      fontFeatures: AdaptersScreenConstants.tabularFigures,
                    ),
                  ),
                  onPressed: _cycleRank,
                ),
                ActionChip(
                  key: const Key('finetune_alpha_chip'),
                  visualDensity: chipDensity,
                  label: Text(
                    'Alpha: ${_alpha.toStringAsFixed(1)}',
                    style: const TextStyle(
                      fontFeatures: AdaptersScreenConstants.tabularFigures,
                    ),
                  ),
                  onPressed: _cycleAlpha,
                ),
                ActionChip(
                  key: const Key('finetune_steps_chip'),
                  visualDensity: chipDensity,
                  label: Text(
                    'Steps: $_steps',
                    style: const TextStyle(
                      fontFeatures: AdaptersScreenConstants.tabularFigures,
                    ),
                  ),
                  onPressed: _cycleSteps,
                ),
              ],
            ),
            const Divider(height: LayoutConstants.spacingLarge),
            ..._buildPlanAdmissionSummary(context, plan),
            const SizedBox(height: 12),
            Align(
              alignment: Alignment.centerRight,
              child: FilledButton.icon(
                key: const Key('start_finetune_job_button'),
                onPressed: (plan == null || plan.admitted)
                    ? _handleStartFinetuneJob
                    : null,
                icon: const Icon(Icons.play_arrow),
                label: const Text(AdaptersScreenConstants.startFinetuneLabel),
              ),
            ),
          ],
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final FinetunePlanPreview? plan = _planPreview;
    final bool isCompact =
        MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;

    return Scaffold(
      appBar: AppBar(
        title: Text(
          isCompact ? 'LoRA Adapters' : 'LoRA Adapters & QLoRA Fine-Tuning',
        ),
        actions: <Widget>[
          TextButton.icon(
            key: const Key('adapters_open_training_studio_button'),
            style: isCompact
                ? TextButton.styleFrom(
                    visualDensity: VisualDensity.compact,
                    padding: const EdgeInsets.symmetric(
                      horizontal: LayoutConstants.spacingSmall,
                    ),
                  )
                : null,
            icon: const OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.reasoningSpark,
              fallbackIcon: Icons.model_training_rounded,
              size: 16.0,
            ),
            label: Text(
              isCompact ? 'Training Studio' : 'Training & Distillation Studio',
            ),
            onPressed: () => showModelTrainingStudioSheet(context),
          ),
        ],
      ),
      body: ListView(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        children: <Widget>[
          Text(
            AdaptersScreenConstants.installedAdaptersTitle,
            style: Theme.of(context).textTheme.titleMedium,
          ),
          const SizedBox(height: LayoutConstants.spacingSmall),
          if (_adapterErrorMessage != null)
            Container(
              key: const Key('adapters_error_banner'),
              padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
              margin: const EdgeInsets.only(
                bottom: LayoutConstants.spacingSmall,
              ),
              decoration: BoxDecoration(
                color: Theme.of(context).colorScheme.errorContainer,
                borderRadius:
                    BorderRadius.circular(LayoutConstants.radiusSmall),
              ),
              child: Text(
                _adapterErrorMessage!,
                style: Theme.of(context).textTheme.bodySmall?.copyWith(
                      color: Theme.of(context).colorScheme.onErrorContainer,
                      fontWeight: FontWeight.w600,
                    ),
              ),
            ),
          if (_adapters.isEmpty)
            const Card(
              child: Padding(
                padding: EdgeInsets.all(LayoutConstants.spacingMedium),
                child: Text(AdaptersScreenConstants.emptyAdaptersNotice),
              ),
            )
          else
            ..._adapters.map(
              (AdapterItemViewModel item) =>
                  _buildAdapterCard(context, item, isCompact: isCompact),
            ),
          const SizedBox(height: LayoutConstants.spacingLarge),
          Text(
            AdaptersScreenConstants.newFinetuneTitle,
            style: Theme.of(context).textTheme.titleMedium,
          ),
          const SizedBox(height: LayoutConstants.spacingSmall),
          _buildFinetuneResourcePlanCard(context, plan, isCompact: isCompact),
        ],
      ),
    );
  }
}

import '../../../rust/api/config.dart' as frb_config;
import '../../../rust/frb_generated.dart';
import 'settings_config_gateway.dart';
import 'settings_patch.dart';

export 'agent_tunables_config_patches.dart';
export 'engine_moe_config_patches.dart';
export 'scheduling_config_patches.dart';
export 'settings_config_patches_ext.dart';

/// Strongly-typed model tier configuration patch factory (`L150.A.3`, `L181.D`).
abstract final class SettingsTierPatch {
  static String _resolveSlotSlug(Object slot) => switch (slot) {
        final String raw => raw,
        final ModelTierSlotSlug enumSlot => enumSlot.slug,
        _ => throw ArgumentError.value(
            slot,
            'slot',
            'Expected tier slot String or ModelTierSlotSlug, got ${slot.runtimeType}',
          ),
      };

  static ModelTierSlotActivePatch modelTierSlotActive(
    Object slot,
    String? modelId,
  ) =>
      ModelTierSlotActivePatch(
        slot: _resolveSlotSlug(slot),
        modelId: modelId,
      );

  static SubagentRoleTierPatch subagentRoleTier(String role, Object slot) =>
      SubagentRoleTierPatch(
        role: role,
        slot: _resolveSlotSlug(slot),
      );

  static UpsertRemoteModelPatch upsertRemoteModel(
    frb_config.ConfigRemoteModelEntryDto entry,
  ) =>
      UpsertRemoteModelPatch(entry: entry);

  static RemoveRemoteModelPatch removeRemoteModel(String id) =>
      RemoveRemoteModelPatch(id: id);
}

/// Interface for gateways or test mocks to directly receive typed tier, scheduling,
/// and advanced configuration patches (`L150.A.3`, `L150.B.1`, `L181.D`).
abstract interface class SettingsTierPatchReceiver {
  Future<frb_config.ConfigOverviewDto> handleTierPatch(Object patch);
}

/// Patch setting or clearing the active model for a model tier slot (`L150.A.3`).
final class ModelTierSlotActivePatch implements SettingsGatewayPatch {
  const ModelTierSlotActivePatch({required this.slot, this.modelId});
  final String slot;
  final String? modelId;

  @override
  void validate() {
    if (slot.trim().isEmpty) {
      throw ArgumentError.value(
          slot, 'slot', 'Model tier slot must not be empty');
    }
  }
}

/// Patch mapping a specialist subagent role to a tier slot (`L150.A.3`).
final class SubagentRoleTierPatch implements SettingsGatewayPatch {
  const SubagentRoleTierPatch({required this.role, required this.slot});
  final String role;
  final String slot;

  @override
  void validate() {
    if (role.trim().isEmpty) {
      throw ArgumentError.value(
          role, 'role', 'Subagent role must not be empty');
    }
    if (slot.trim().isEmpty) {
      throw ArgumentError.value(
          slot, 'slot', 'Model tier slot must not be empty');
    }
  }
}

/// Patch inserting or updating a remote catalogue model entry in browser/gateway storage (`L150.A.3`).
final class UpsertRemoteModelPatch implements SettingsGatewayPatch {
  const UpsertRemoteModelPatch({required this.entry});
  final frb_config.ConfigRemoteModelEntryDto entry;

  @override
  void validate() {
    if (entry.id.trim().isEmpty) {
      throw ArgumentError.value(
        entry.id,
        'id',
        'Remote catalogue model ID must not be empty.',
      );
    }
    if (entry.remoteModelId.trim().isEmpty) {
      throw ArgumentError.value(
        entry.remoteModelId,
        'remoteModelId',
        'Remote model identifier must not be empty.',
      );
    }
  }
}

/// Patch removing a remote catalogue model entry from browser/gateway storage (`L150.A.3`).
final class RemoveRemoteModelPatch implements SettingsGatewayPatch {
  const RemoveRemoteModelPatch({required this.id});
  final String id;

  @override
  void validate() {
    if (id.trim().isEmpty) {
      throw ArgumentError.value(
        id,
        'id',
        'Remote catalogue model ID must not be empty.',
      );
    }
  }
}

/// Extension on [SettingsConfigGateway] supporting typed tier, scheduling, MoE, and agent patches (`L181.D`).
extension SettingsConfigGatewayPatchExtension on SettingsConfigGateway {
  Future<frb_config.ConfigOverviewDto> applyPatch(Object patch) async {
    validateDynamicConfigPatch(patch);
    if (this is SettingsTierPatchReceiver) {
      return (this as SettingsTierPatchReceiver).handleTierPatch(patch);
    }
    if (patch is SettingsPatch) {
      return apply(patch);
    }
    if (isRealRustLibBridgeReady) {
      return const FrbSettingsConfigGateway().handleTierPatch(patch);
    }
    if (patch is ModelTierSlotActivePatch || patch is SubagentRoleTierPatch) {
      return snapshot();
    }
    if (patch is UpsertRemoteModelPatch || patch is RemoveRemoteModelPatch) {
      throw UnsupportedError(
        'Gateway $runtimeType does not support ${patch.runtimeType}; implement SettingsTierPatchReceiver.',
      );
    }
    final frb_config.ConfigOverviewDto current = await snapshot();
    final String? updatedToml = tryApplyDynamicPatchToToml(patch, current);
    if (updatedToml != null) {
      return apply(RawTomlPatch(updatedToml));
    }
    throw ArgumentError('Unsupported patch type: ${patch.runtimeType}');
  }
}
